import argparse
import os
import time
 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision
import torchvision.transforms as transforms
 
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler
 
# --------------------------------------
# Command line arguments
# --------------------------------------
 
parser = argparse.ArgumentParser(
    description="CIFAR-10 DDP example",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
 
parser.add_argument(
    "--batch-size",
    type=int,
    default=128,          
    help="Batch size per GPU for training",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of epochs for training",
)
parser.add_argument(
    "--lr",
    type=float,
    default=0.004,        
    help="Learning rate",
)
parser.add_argument(
    "--target-accuracy",
    type=float,
    default=0.85,
    help="Target accuracy for early stopping",
)
parser.add_argument(
    "--patience",
    type=int,
    default=2,
    help="Number of consecutive epochs that must meet target accuracy",
)
parser.add_argument(
    "--model",
    type=str,
    default="WideResNet",
    choices=["SimpleConvNet", "WideResNet"],
    help="Model architecture to use",
)
parser.add_argument(
    "--num-nodes",
    type=int,
    default=1,
    help="Number of nodes used for distributed training",
)
parser.add_argument(
    "--node-id",
    type=int,
    default=0,
    help="ID of this node",
)
parser.add_argument(
    "--num-gpus",
    type=int,
    default=1,
    help="Number of GPUs per node",
)
 
args = parser.parse_args()
 
 
# --------------------------------------
# Model: SimpleConvNet
# --------------------------------------
 
class SimpleConvNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, num_classes)
 
    def forward(self, x):
        z = self.conv1(x)
        z = F.relu(z)
        z = self.conv2(z)
        z = F.relu(z)
        z = F.max_pool2d(z, 2)
        z = torch.flatten(z, 1)
        z = self.fc1(z)
        z = F.relu(z)
        y = self.fc2(z)
        return y
 
 
# --------------------------------------
# Model: WideResNet
# --------------------------------------
 
class cbrblock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(cbrblock, self).__init__()
        self.cbr = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                stride=(1, 1),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
        )
 
    def forward(self, x):
        out = self.cbr(x)
        return out
 
 
class conv_block(nn.Module):
    def __init__(self, input_channels, output_channels, scale_input):
        super(conv_block, self).__init__()
        self.scale_input = scale_input
        if self.scale_input:
            self.scale = nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=1,
                stride=(1, 1),
                padding="same",
            )
        self.layer1 = cbrblock(input_channels, output_channels)
        self.dropout = nn.Dropout(p=0.01)
        self.layer2 = cbrblock(output_channels, output_channels)
 
    def forward(self, x):
        residual = x
        out = self.layer1(x)
        out = self.dropout(out)
        out = self.layer2(out)
        if self.scale_input:
            residual = self.scale(residual)
        out = out + residual
        return out
 
 
class WideResNet(nn.Module):
    def __init__(self, num_classes):
        super(WideResNet, self).__init__()
        nChannels = [3, 16, 160, 320, 640]
 
        self.input_block = cbrblock(nChannels[0], nChannels[1])
        self.block1 = conv_block(nChannels[1], nChannels[2], True)
        self.block2 = conv_block(nChannels[2], nChannels[2], False)
        self.pool1 = nn.MaxPool2d(2)
        self.block3 = conv_block(nChannels[2], nChannels[3], True)
        self.block4 = conv_block(nChannels[3], nChannels[3], False)
        self.pool2 = nn.MaxPool2d(2)
        self.block5 = conv_block(nChannels[3], nChannels[4], True)
        self.block6 = conv_block(nChannels[4], nChannels[4], False)
        self.pool = nn.AvgPool2d(7)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(nChannels[4], num_classes)
 
    def forward(self, x):
        z = self.input_block(x)
        z = self.block1(z)
        z = self.block2(z)
        z = self.pool1(z)
        z = self.block3(z)
        z = self.block4(z)
        z = self.pool2(z)
        z = self.block5(z)
        z = self.block6(z)
        z = self.pool(z)
        z = self.flat(z)
        y = self.fc(z)
        return y
 
 
# --------------------------------------
# Training and testing loops
# --------------------------------------
 
def train(model, optimizer, train_loader, loss_fn, device, scaler):
    total_labels = 0
    correct_labels = 0
 
    model.train()
 
    for images, labels in train_loader:
        labels = labels.to(device, non_blocking=True)
        images = images.to(device, non_blocking=True)
 
        optimizer.zero_grad()
 
        
        with autocast():
            outputs = model(images)
            loss = loss_fn(outputs, labels)
        
 
      
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
 
        predictions = torch.max(outputs, 1)[1]
        total_labels += labels.size(0)
        correct_labels += (predictions == labels).sum().item()
 
    t_accuracy = correct_labels / total_labels
    return t_accuracy
 
 
def test(model, test_loader, loss_fn, device):
    total_labels = 0
    correct_labels = 0
    loss_total = 0.0
 
    model.eval()
 
    with torch.no_grad():
        for images, labels in test_loader:
            labels = labels.to(device, non_blocking=True)
            images = images.to(device, non_blocking=True)
 
            
            with autocast():
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            
 
            predictions = torch.max(outputs, 1)[1]
            total_labels += labels.size(0)
            correct_labels += (predictions == labels).sum().item()
            loss_total += loss.item()
 
    v_accuracy = correct_labels / total_labels
    v_loss = loss_total / len(test_loader)
 
    return v_accuracy, v_loss
 
 
# --------------------------------------
# DDP setup / cleanup
# --------------------------------------
 
def setup_process_group(local_rank, args):
    world_size = args.num_nodes * args.num_gpus
    global_rank = args.node_id * args.num_gpus + local_rank
 
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
 
    torch.cuda.set_device(local_rank)
 
    dist.init_process_group(
        backend="nccl",
        rank=global_rank,
        world_size=world_size,
    )
 
    return global_rank, world_size
 
 
def cleanup_process_group():
    dist.destroy_process_group()
 
 
# --------------------------------------
# Worker function run once per GPU
# --------------------------------------
 
def main_worker(local_rank, args):
    global_rank, world_size = setup_process_group(local_rank, args)
 
    torch.manual_seed(123)
 
    device = torch.device(f"cuda:{local_rank}")
 
    
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),   
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
   
 
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
 
    if local_rank == 0:
        torchvision.datasets.CIFAR10(
            "./data", download=True, transform=transform_train
        )
        torchvision.datasets.CIFAR10(
            "./data", download=True, train=False, transform=transform_test
        )
 
    dist.barrier()
 
    train_set = torchvision.datasets.CIFAR10(
        "./data", download=False, transform=transform_train
    )
    test_set = torchvision.datasets.CIFAR10(
        "./data", download=False, train=False, transform=transform_test
    )
 
    train_sampler = DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=global_rank,
        shuffle=True,
    )
 
    test_sampler = DistributedSampler(
        test_set,
        num_replicas=world_size,
        rank=global_rank,
        shuffle=False,
    )
 
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        drop_last=True,
        num_workers=4,       
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=True,
    )
 
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        sampler=test_sampler,
        drop_last=False,
        shuffle=False,
        num_workers=4,        
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=True,
    )
 
    num_classes = 10
 
    if args.model == "SimpleConvNet":
        model = SimpleConvNet(num_classes).to(device)
    else:
        model = WideResNet(num_classes).to(device)
 
    model = DDP(model, device_ids=[local_rank])
 
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )
 
    scaler = GradScaler()
 
    if global_rank == 0:
        print("Arguments:", args, "\n")
        print(f"World size = {world_size}")
        print(f"Using {args.num_nodes} node(s), {args.num_gpus} GPU(s) per node\n")
 
    val_accuracy = []
    total_time = 0.0
 
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
 
        start_time = time.time()

        t_accuracy = train(model, optimizer, train_loader, loss_fn, device, scaler)

        epoch_time = time.time() - start_time
        total_time += epoch_time

        scheduler.step()
 
        local_images_per_sec = len(train_loader) * args.batch_size / epoch_time
 
        v_accuracy, v_loss = test(model, test_loader, loss_fn, device)
 
        train_acc_tensor = torch.tensor(t_accuracy, dtype=torch.float32, device=device)
        val_acc_tensor = torch.tensor(v_accuracy, dtype=torch.float32, device=device)
        val_loss_tensor = torch.tensor(v_loss, dtype=torch.float32, device=device)
 
        dist.all_reduce(train_acc_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(val_acc_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.AVG)
 
        t_accuracy = train_acc_tensor.item()
        v_accuracy = val_acc_tensor.item()
        v_loss = val_loss_tensor.item()
 
        images_per_sec_tensor = torch.tensor(
            local_images_per_sec, dtype=torch.float32, device=device
        )
        dist.reduce(images_per_sec_tensor, dst=0, op=dist.ReduceOp.SUM)
 
        val_accuracy.append(v_accuracy)
 
        if global_rank == 0:
            images_per_sec = images_per_sec_tensor.item()
 
            print(
                "Epoch = {:2d}: Epoch Time = {:5.3f}, Cumul. Time = {:5.3f}, "
                "Samples/Sec = {:5.3f}, Training Accuracy = {:5.3f}, "
                "Validation Loss = {:5.3f}, Validation Accuracy = {:5.3f}".format(
                    epoch + 1,
                    epoch_time,
                    total_time,
                    images_per_sec,
                    t_accuracy,
                    v_loss,
                    v_accuracy,
                )
            )
 
        if args.patience <= epoch and all(
            args.target_accuracy <= acc for acc in val_accuracy[-args.patience:]
        ):
            if global_rank == 0:
                print("Early stopping after epoch {}".format(epoch + 1))
            break
 
    cleanup_process_group()
 
 
# --------------------------------------
# Main
# -------------------------------------
 
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This DDP script requires CUDA GPUs.")
 
    mp.spawn(
    main_worker,
        nprocs=args.num_gpus,
        args=(args,),
    )


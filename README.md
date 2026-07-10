Changing the original file to DDP took multiple key steps. In the original cifar10.py , everything ran as a single process, so there was no need for coordination. In cifar10_ddp.py, we added a setup_process_group() function that calls dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size ). This step is like setting up communication between all the GPUs so they know about each other. Without it, each GPU would train its own model independently with no sharing. The NCCL backend is used because it is designed to make communication between GPUs fast and efficient.

Inside setup_process_group(), we compute two important values called world_size and global_rank. The world_size represents the total number of processes, which is the same as the number of GPUs being used. The global_rank gives each process a unique ID. For example, if there are two GPUs, one process will have rank 0 and the other will have rank 1. These values allow PyTorch to understand how many processes are running and how they are organized. 

In the original script, everything was hardcoded to run on GPU 0. In the DDP version, each process is assigned its own GPU using the local_rank. This means that process 0 runs on GPU 0 and process 1 runs on GPU 1. This prevents multiple processes from trying to use the same GPU, which would slow down training.

Originally, the DataLoader used shuffle=True, which meant that every GPU would see the same dataset in a different order. In the DDP version, we use a DistributedSampler instead. This sampler splits the dataset so that each GPU only sees a portion of the data. For example, with two GPUs and 50,000 images, each GPU would process 25,000 different images. This avoids duplicate work and improves efficiency. 

At the beginning of each epoch, we call train_sampler.set_epoch(epoch). This ensures that the data is shuffled differently every time. Without this step, each GPU would see the same data split in the same order for every epoch, which can hurt training performance. In the original script, regular shuffling handled this automatically.
After moving the model to the correct GPU, we wrap it using DDP(model, device_ids=[local_rank]). This is the main part of distributed training. During training, each GPU computes gradients, and DDP automatically averages them across all GPUs before updating the model. This keeps all versions of the model synchronized. 

In the original script, downloading the dataset was simple because there was only one process. In the DDP version, multiple processes could try to download the dataset at the same time, which can cause errors. To avoid this, only the process with rank 0 downloads the data, and the others wait using dist.barrier(). Once the download is complete, all processes continue.

Since each GPU only processes part of the dataset, its accuracy and loss values are not complete. We use dist.all_reduce to average these values across all GPUs so we get the overall results. For throughput, which measures images processed per second, we add the values from all GPUs because the total speed is the sum of their work. 

With multiple processes running, every print statement would appear multiple times. To keep the output clean, we only allow the process with global_rank equal to 0 to print. This makes the logs easier to read and similar to a single-GPU run. 

The original script ran as a single process. In the DDP version, we use mp.spawn(...) to start one process per GPU. Each process runs the same function but works on a different GPU. This is what allows the program to run in parallel and speed up training.

**1. Process Topology and Rank Assignment**
![Process Topology](Screenshot_2026-05-05_at_5.18.40_PM.png)

The local_rank identifies the GPU within a node, while the global_rank uniquely identifies each process across all nodes. 
Lines of code that pin each processes to its Gpu:
Global rank calculation: global_rank = args.node_id * args.num_gpus + local_rank
Gpu assignment: torch.cuda.set_device(local_rank)
Process creation: mp.spawn(main_worker, nprocs=args.num_gpus, args=(args,))
Lastly, :
Process group initialization:
dist.init_process_group(
backend="nccl",
rank=global_rank,
world_size=world_size
)
This starts communication with all processes in the distributed training setup.
Each GPU is given one process, making it a parallel computation and synchronized gradient updates across GPUs.

**2.Data partitionin**

Distributed Sampler is necessary because it splits the CIFAR-10 dataset across the GPU processes for both the training and validation datasets. This ensures that each process receives a different shard of the dataset. 
At the beginning of each epoch we call train_sampler.set_epoch(epoch). This is required because it reshuffles the training data differently each epoch. Without this each process may ordering every epoch, which would be ineffective for training.

**3. Gradient Synchronization**

Before training, DDP gives each GPU a replica/copy of the model. Each replica has a different piece of the data, so every gpu is working with different inputs on the same batch. Suring the call to the backward pass, gradients are computed with their own local losses in mind which were achieved from the replicas given. An all-reduce operation is then launched on the gradients. Each rank gives it’s local gradient, the operation computes the mean accross all the ranks, and every rank gets said mean gradient. The all reduce actions and backward passes are layered over one another, so gradients are being computed while earlier layers are being averaged.
All replicas stay identical after the optimizer step because after the all-reduce, every replica has the same gradient tensors.

**4. Metric aggregation**
Accuracy and loss: averaged across ranks:

train_acc_tensor = torch.tensor(t_accuracy, dtype=torch.float32, device=device)
val_acc_tensor   = torch.tensor(v_accuracy, dtype=torch.float32, device=device)
val_loss_tensor  = torch.tensor(v_loss,     dtype=torch.float32, device=device)


dist.all_reduce(train_acc_tensor, op=dist.ReduceOp.AVG)
dist.all_reduce(val_acc_tensor,   op=dist.ReduceOp.AVG)
dist.all_reduce(val_loss_tensor,  op=dist.ReduceOp.AVG)

Throughput: summed, then only rank 0 holds the result:

images_per_sec_tensor = torch.tensor(local_images_per_sec, dtype=torch.float32, device=device)
dist.reduce(images_per_sec_tensor, dst=0, op=dist.ReduceOp.SUM)
Accuracy and Loss are already normalized quantities. If we were to sum them, the numbers would grow with the world size and would give a useful value. An average gives a number as if we worked on the full data set in one pass. The value for images_per_sec is an absolute rate. It's a meaningful count of something. If two GPUs process 500 images per second, the entire program processes 1000 images in total.

**5. Correctivness and scaling** (This chart and data is before attempting the optimization challenge)

Present the epoch log from your two-GPU run on Falcon. In a table, compare 1 GPU vs. 2 GPUs: cumulative time to stopping criterion, images/sec, and final validation accuracy. Relate the observed speedup to Amdahl's law and identify any bottleneck.

![Gpu1and2](Screenshot_2026-05-05_at_5.26.52_PM.png)

Speedup = 152.122/128.278 = 1.19
The two-GPU run completed was faster than  one-GPU run, reducing total training time from 152.122 seconds to 128.278 seconds. Although using 2 gpus instead of one is faster it is not perfectly linear because of the overhead during gradient synchronization and the portions of the data that are not paralized. These results agree with amdahls law that says gpus improve speedup but improvement is limited by sequential factors. 

**6. Optimization**

At first I changed the batch size from 32 to 64 and the number of workers from 2 to 4 this did not work and actually increased the time from 128.278 seconds to 138.915 seconds. This was the first attempt for optmizaiton: ![Optimization Attempt 1](PNG_image.png)

In our second attempt, we added autocast and gradscaler, and ran math in float16 since GPUs do that faster. We increased the batch size to 128 so there were fewer sync events between GPUs, causing less conversation overhead. We scaled up the learning rate to match the increase in batch size. OneCycleLRScheduler sets the learning rate higher and lower during training, helping the model converge faster. We increased the number of workers so data loads faster. Lastly, we took out the slower transforms and kept horizontal flip. It’s fast and still improves accuracy.
[Optimization Attempt 2](Screenshot_2026-05-06_233844.png)

The stopping criterion was a validation accuracy of 0.85. The criterion is first met at epoch 8. At epoch 8, the cumulative training time is 110 seconds.  The training completed after epoch 9 with a total cumulative time of 123 seconds.



AI log:

1. What changes do I need to make to convert my CIFAR-10 training script to Distributed Data Parallel (DDP)?

2. What is the difference between local rank, global rank, and world size in DDP?

3. How does DistributedSampler split the dataset across GPUs?

4. What does gradient synchronization mean in DDP?

5. Why is my two-GPU speedup not exactly 2x faster than one GPU?

6. How do I use sbatch to submit my training job on Falcon?

7. How do I check whether my Slurm job is pending or running?

8. How do I read my output and error log files after a job finishes?

9. What does this error mean: “SyntaxError: '(' was never closed”?

10. What does this error mean: “TabError: inconsistent use of tabs and spaces in indentation”?

11. How do I check my Python file for syntax errors before submitting a Slurm job?

12. How do I interpret Samples/Sec and cumulative training time in my output logs?

13. How should I compare my 1-GPU and 2-GPU runs for the Correctness and Scaling section?

14. How do I create a process topology and rank assignment diagram for my README?

15. How do I embed images inside a GitLab README.md file?

16. How do I optimize my training job for the bonus benchmarking section?

17. Why did increasing batch size improve throughput but increase total training time?

18. Should I increase the learning rate when increasing batch size?

20. How do I explain gradient synchronization and data partitioning in my presentation slides?









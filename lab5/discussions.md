# Lab 6 discussions

Cite any sources you consult and any discussions you had with your peers or the teaching staff.

## Prep

What is unified addressing for working with CUDA devices? How is it different from unified *memory*, and what does it *not* give you?

1. Unified Virtual Addressing means the CPU and GPUs share a virtual address space. A pointer can identify memory locations across devices for a single process. Unified Memory means CUDA manages memory accessibility and data movement between the CPU and GPUs on your behalf. Using just Unified Virtual Addressing doesn't guarantee that a device can access another device's memory, automatically transfer data, or synchronize memory accesses.

How is the GPU able to read from physical addresses in host memory? (The apparent contradiction being that our user-space process on the CPU sees virtual addresses, and communicates these addresses to the GPU, yet the GPU is able to read these addresses in host memory without going through the CPU's page table.)

2. The CUDA driver pins the host pages so their physical locations are fixed. It also creates mappings in the GPU's page tables. Unified Virtual Addressing allows the same pointer to refer to those pages on both devices. The GPU translates the pointer using its mappings and accesses host memory over PCIe without consulting the CPU's page table on each read.

Briefly explain how we are able to use one all-reduce kernel with both the P2P and net transports.

3. Both give the kernel a set of buffer slots and head and tail counters. With P2P, the sender writes into the receiver's GPU memory. With net, a CPU proxy uses MPI to move data between the two nodes' buffers. The kernel can use the same rules for filling and consuming slots in both cases.

In a P2P connection, where (sender vs receiver) does each of the head and tail counters live, and why? How about the data?

4. The head lives on the sender's GPU. The receiver updates it when it frees a slot. The tail and data slots live on the receiver's GPU. The sender writes the data there and moves the tail up to show that the data is ready. This keeps repeated reads local. The sender polls the head for space, and the receiver polls the tail for data and reads the data locally.

What is a volatile read and why is it necessary in PENNY and NCCL? Why is it not sufficient on its own for tracking our buffer state?

5. A volatile read means the compiler has to reload a value each time the code reads it. A peer GPU or proxy thread can change a counter while a thread is polling it. Reusing an old value from a register could leave the thread waiting forever. Volatile reads don't order accesses to the counter and the data. For example, the receiver could see an updated tail before the data is actually visible.

What is the difference between `pennyBarrier` and `pennyFence`? Describe what can go wrong in one step of a primitive without each of them.

6. `pennyBarrier` makes all threads in a block wait until everyone reaches the barrier. Without it, thread 0 could advance the tail while other threads are still writing their parts of the slot. `pennyFence` orders the calling thread's memory accesses across the system. Without it, even if all threads have finished issuing their writes, the peer could see the tail update before the slot contents. Just the fence will not wait for other threads.

Why must every rank do the same number of steps on a connection, including steps that carry no data?

7. Both ends of a connection use the step number to select the same slot (`step % nSlots`). Empty steps also advance the counters. If the sender skips one, the receiver could expect the next chunk to be the missing one or wait forever for a tail update. The counters persist across all-reduce calls, so this can also affect later calls.

Sources for Prep: [Lab guide, sections 2 and 4–6](guide.md), [P2P connection setup](src/transport/p2p.cc), [device primitives](src/device/primitives.h), and [Task 1A](README.md#task-1a-flow-control).

## Part 1

Why do you think peers sit below channels in NCCL's (and PENNY's) hierarchy, rather than the other way around?

1. Each channel handles its own part of the buffer and can have a different ring order. A rank could send to rank 1 on one channel and rank 3 on another. By keeping peers under each channel, the block working on that channel look up its neighbors. Even when two channels use the same neighbor, each has its own slots and counters. That means freeing a slot on one channel doesn't ever accidentally free a slot on the other.

PENNY uses CUDA IPC to share GPU memory between the processes of a node. NCCL still has CUDA IPC as a legacy option, but prefers CUDA Virtual Memory Management. What are the advantages of the newer interface?

2. CUDA Virtual Memory Management separates allocating physical memory from mapping it into a process's virtual address space, and from granting GPUs access. This gives the library more fine-grained control than legacy CUDA IPC. It can grant a neighboring GPU access to just the communication buffer it needs without any unnecessary peer mappings when the number of GPUs grows.

Sources for Part 1 include [section 8 of the lab guide](guide.md#8-the-hierarchy-from-the-buffers-up-to-the-communicator), [PENNY's channel setup](src/channel.cc), and [NVIDIA's overview of CUDA VMM](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/).

## Part 2 design

Task 2A: your design note.

## Part 2

1.
2.
3.

## Part 3

Task 3A: your benchmark results (a plot or a table) and what they show.

Task 3B: the step times, the all-reduce times, and the loss curves.

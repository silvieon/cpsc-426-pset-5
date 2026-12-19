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

<!--
============================================================================
[2026-12-19] Part 2 (tree) -- ADDED: Task 2A design note
  Chose a two-level tree over recursive doubling. Covers: the algorithm
  (per-channel tree on the ring order, up phase then down phase in
  slot-sized chunks), peers, the topology record, connection setup (union
  of ring and tree peers, deduplicated), the primitive changes, and the
  test plan.
============================================================================
-->

We chose a tree. Each channel has its own tree, and it is built in two levels so that it follows the topology:

Within a node, we take the channel's node segment from `pennyRingOrder` (the ranks of each node are contiguous, and channel `c` starts the node at local rank `c % localSize`). Over the positions `j` in that segment we build a binary heap: the parent is `(j-1)/2` and the children are `2j+1` and `2j+2`. Position 0 is the node's leader for that channel.
Across nodes, the leaders form a binary heap over the node index, rotated by the channel id (`(node - c) mod nNodes`). This gives each channel a different root node.

The tree crosses between nodes only `nNodes - 1` times. As in our 1D ring, each channel crosses at a different GPU, so the channels spread their inter-node traffic over different GPUs and NICs. On one node, the tree is a plain binary tree of depth `floor(log2 P)`, and its root moves with the channel.

The schedule for a channel's part of the buffer works in chunks of `slotElems()`. The two phases run one after the other, and each phase is pipelined over its chunks:

up: for each chunk, a leaf sends its input to its parent. An interior rank receives from all of its children, adds its own input, and sends the partial sum to its parent. The root receives from its children, adds its input and writes the sum to `output`.
down: for each chunk, the root sends `output` to its children. An interior rank receives from its parent, writes the chunk to `output` and forwards it to its children. A leaf receives from its parent into `output`.

All ranks of a channel compute the same chunk count from `count`, so each connection sees the same number of steps on both ends. A count of 0 gives 0 chunks on every rank. In the up phase only the root writes `output`, and each rank reads its own `input[i]` before anything writes `output[i]`, so in-place calls are safe. We will not overlap the two phases (the root could start the down phase of chunk `k` while chunk `k+1` is still going up). This costs latency but keeps the step counts easy to check.

Each rank has at most one parent and at most 4 children: 2 within its node, plus 2 other-node leaders if it is a leader itself. It needs a send and a recv connection to each of them. Many of these peers are also ring neighbors.

**Topology record.**

- Add `pennyAlgoTree = 1` to `PennyAlgorithm`, and accept it in `pennyCommSetAlgorithm`.
- Add `PennyDevTree { int parent; int nChildren; int children[PENNY_TREE_MAX_CHILDREN]; }`, with `parent = -1` at the root and a max of 4 children. It goes into `PennyDevChannel` next to `ring`.
- Add a host-side `PennyTree` in `PennyChannel`.
- A new `src/graph/tree.cc` gets a function `pennyTreeLinks(peers, channelId, rank, &tree)`. It calls `pennyRingOrder`, so every rank derives the same tree from the same rank and node table.
- `init.cc` copies the tree record to the GPU with the ring record.

**Connection setup.** `pennyCommSetAlgorithm` can run after the communicator exists, so `pennyCommCreate` connects both topologies up front. `pennyChannelConnect` will take the deduplicated union of these:

- the ring's recv from `prev` and send to `next`
- the tree's send and recv to the parent and to each child

Then it runs the existing setup, exchange and connect loop over that list. The deduplication is required: the setup tag only encodes (channel, send end), so two exchanges with the same peer and direction on one channel could not be told apart. The 2-rank ring already depends on there being at most one send and one recv connection per peer and channel, so the P2P and net transports, including the proxy, need no changes. The ring and the tree share a connection to a common peer. This is safe because both ends of a connection always advance its persistent `step` together, whichever algorithm ran.

**Primitives.** `PennyPrims` changes from one connection in each direction to small arrays: `recvConns[]`, `recvSteps[]`, `nRecv`, and the same for send, with a max of 4. The changes:

- `init` takes the peer lists explicitly. `pennyRunAllReduce` selects the lists for each algorithm and phase:
  - ring: `{prev} -> {next}`
  - tree up: `{children} -> {parent}`
  - tree down: `{parent} -> {children}`

  The tree uses two `PennyPrims` instances, one for each phase. The connection sets of the two phases do not overlap, so their step counters never conflict.
- `waitPeer` loops until every recv connection has data and every send connection has space. An empty list is ready immediately (a leaf in the up phase, the root in the down phase).
- `postPeer` writes `sizes` on every send connection, then does the fence and barrier, then advances every counter.
- `genericOp` adds all receive slots, plus the input if used, writes the output if used, and copies the result to every send slot. `recvSlot(k)` and `sendSlot(k)` take the index of the connection.
- The ring passes lists of one element each, so its schedule and the five primitives stay the same.
- The tree uses `send` (leaf, up), `recvReduceSend` (interior, up), a new `recvReduceCopy` (root, up), `copySend` (root, down), `recvCopySend` (interior, down) and `recv` (leaf, down).
- `init` aborts if any listed connection is missing, and `finish` writes back every step counter.

**Testing.**

- A new `test_tree`, built like `test_ring` and covering the same node shapes and channel ids, checks for each channel that:
  - parent and child links agree on both sides
  - the tree is connected and has no cycles, with one root
  - no rank has more than 4 children
  - there are exactly `nNodes - 1` inter-node edges, both of whose ends are leaders
  - each channel's leader is local rank `c % localSize`
  - the result is deterministic
- In `test_device_sim`, `SimWorld` will wire up the same deduplicated union of connections and set the tree record. The test then runs `testAllReduce` with algorithm 1 over:
  - 2–9 ranks, including counts that are not powers of two
  - several channels
  - counts of 0, 1, fewer than P, not a multiple of the slot, and many chunks
  - both in-place and out-of-place buffers

  It also alternates ring and tree calls on one world, to check that the shared step counters stay consistent.
  
<!-- ======================== end [2026-12-19] ============================ -->

## Part 2

1.
2.
3.

## Part 3

Task 3A: your benchmark results (a plot or a table) and what they show.

Task 3B: the step times, the all-reduce times, and the loss curves.

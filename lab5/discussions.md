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
## Part 2


1. Let `N` be the buffer size in bytes and `P` the number of ranks. The counts below are for the whole buffer: channels split `N` but do not change the totals.

   **Ring.** Reduce-scatter and then all-gather, each `P - 1` steps that move `N / P` bytes. Each rank sends `2 (P - 1) / P · N` bytes, which is less than `2N`, and every rank sends the same amount. There are `2 (P - 1)` steps in sequence per pass over the buffer, so the latency term grows linearly in `P`.

   **Tree (ours).** A binary tree in two levels: a heap over the ranks of a node, then a heap over the node leaders. In the up phase, every rank except the root sends `N` to its parent. In the down phase, every rank sends `N` to each of its children. So a rank sends `N` (leaf), up to `3N` (interior rank with 2 children), `2N` (root with 2 children), or up to `5N` (a leader with a parent, 2 local children and 2 leader children). The load is uneven, and the busiest ranks send more than in the ring. The depth is `d = floor(log2 L) + floor(log2 M)` for `L` ranks per node and `M` nodes (`floor(log2 P)` on one node). Each phase is pipelined over the `n = ceil(N / slot)` chunks of a channel, and we do not overlap the phases, so there are about `2 (d + n - 1)` steps in sequence. The latency term is `2d`, which is `O(log P)`.

2. Ring is best for large buffers, on any topology where every rank has a fast link to the next one (a ring maps well onto PCIe or NVLink inside a node, with only a few crossings between nodes). It sends the minimum number of bytes and keeps every link busy in both directions, but it pays `2 (P - 1)` latencies. Tree is best for small buffers and many ranks, especially across nodes, where each step in sequence costs a network latency. It pays only `2d` of them. Our measurements agree. Across two nodes (4 ranks), the tree's latency for a 4-byte all-reduce is 71–77 µs, against 120–131 µs for the ring: the ring needs 6 steps in sequence, each limited by a network hop, and the tree needs 4, of which only 2 cross the network. For large buffers the ring wins on both setups. On one node with 2 ranks, the tree is just "send up, send back". Its two phases run one after the other, so each direction of the link idles half the time, and it gets about half the ring's bandwidth (3.9 vs 8.0 GB/s at 128 MB and 2 channels). With 16 channels across nodes the tree almost catches up with the ring (11.4 vs 11.8 GB/s at 128 MB). We think this is because each channel's tree has a different root node, so at any moment some channels push data up in one direction and others in the other direction, and the network link, which limits both algorithms, is used in both directions.

3. The ring was built into the channel record, the connection setup and the primitives, so we generalized all three. We added `pennyAlgoTree = 1` and a `PennyDevTree` record (parent, up to 4 children) next to the ring record in each channel, built on every rank by `pennyTreeLinks` (`src/graph/tree.cc`) from the same `pennyRingOrder`, so that all ranks agree. `pennyChannelConnect` now connects the deduplicated union of the ring's and the tree's peers, so a ring neighbor that is also a tree neighbor shares one connection. This is safe because both ends of a connection always advance its step counter together. `PennyPrims` now holds arrays of up to 4 send and 4 receive connections instead of one of each. `waitPeer`, `postPeer` and `genericOp` loop over them (`genericOp` adds all receive slots and copies to all send slots). The ring passes lists of length one, so its schedule did not change. The tree schedule uses one `PennyPrims` for the up phase (children → parent) and one for the down phase (parent → children). We tested the tree with a new `test_tree` (links agree, one root, no cycles, `nNodes - 1` edges between nodes) and with the tree cases in `test_device_sim`.

## Part 3


### Task 3A: benchmark

![bus bandwidth vs size](results/plots/busbw_vs_size.png)

![bus bandwidth vs channels](results/plots/busbw_vs_channels.png)

Latency of a 4-byte all-reduce, and bus bandwidth at the two DDP bucket sizes and at 128 MB:

| One node (2× A6000) | 4 B (µs) | 1 MB (GB/s) | 25 MB | 128 MB |
|---|---|---|---|---|
| PENNY ring, 2 ch | 38 | 8.7 | 7.6 | 8.0 |
| PENNY ring, 16 ch | 38 | 5.7 | 15.0 | 15.5 |
| PENNY tree, 2 ch | 48 | 4.0 | 3.9 | 3.9 |
| PENNY tree, 16 ch | 42 | 4.4 | 11.5 | 13.1 |
| NCCL match, 2 ch | 35 | 10.6 | 18.1 | 18.7 |
| NCCL match, 16 ch | 36 | 9.6 | 18.5 | 19.2 |
| NCCL tuned | 23 | 10.0 | 18.6 | 19.2 |
| MPI (host-staged) | 29 | 3.4 | 4.2 | 4.2 |

| Two nodes (2× 2× H100) | 4 B (µs) | 1 MB (GB/s) | 25 MB | 128 MB |
|---|---|---|---|---|
| PENNY ring, 2 ch | 121 | 2.7 | 2.9 | 3.0 |
| PENNY ring, 16 ch | 132 | 4.5 | 10.8 | 11.8 |
| PENNY ring, 16 ch, `--map-by node` | 134 | 4.6 | 10.8 | 11.8 |
| PENNY tree, 2 ch | 77 | 1.3 | 1.9 | 1.9 |
| PENNY tree, 16 ch | 74 | 1.9 | 9.2 | 11.4 |
| NCCL match, 2 ch | 101 | 6.6 | 11.0 | 11.3 |
| NCCL match, 16 ch | 103 | 7.0 | 5.1* | 16.9 |
| NCCL tuned | 60 | 6.7 | 5.1* | 23.7 |
| MPI (host-staged) | 30 | 4.3 | 4.7 | 4.6 |

*Single measurement, well below the sizes on either side (e.g. NCCL match at 16 MB reaches 19.5 GB/s). We treat it as an outlier, probably other traffic on the shared cloud network. We did not have time to repeat it.

The ring has the higher bandwidth everywhere. The tree has the lower latency across nodes (74–77 µs vs 121–134 µs), because it has fewer steps in sequence over the network (see Part 2, question 2). On one node with only 2 ranks, the tree has no latency advantage and half the bandwidth, because its two phases do not overlap.

With `--nccl match`, NCCL uses the same ring, the same Simple protocol and the same channel count, and it reaches 17.4 GB/s on one node with a single channel, where our ring reaches 4.1. So the gap is in the throughput of one channel, not in the algorithm. In `genericOp`, each thread moves one scalar element per loop iteration, and the slot pointers are recomputed in the inner loop. One block of 512 threads doing 4-byte accesses across PCIe cannot keep enough memory operations in flight to fill the link. NCCL uses 16-byte vector loads and unrolls its copy loop. Adding channels adds blocks and so more accesses in flight, which is why PENNY scales almost linearly with channels (4.1 → 8.0 → 13.5 → 14.3 → 15.5 GB/s on one node) while NCCL is already near its peak with one channel. Vectorizing the copy loop is the change we would make next. For small buffers, PENNY's latency floor (38 µs on one node) is above NCCL's tuned 23 µs: each step of our Simple protocol waits for a counter, does a fence and a barrier and then writes a counter, while tuned NCCL picks its low-latency protocol, which sends a flag with the data.

Up to about 256 KB on one node, and up to about 1 MB across nodes, host-staged MPI matches or beats PENNY, and across nodes it has by far the lowest latency (30 µs). For a tiny buffer, a copy to the host and one MPI message cost less than a kernel launch plus `2 (P - 1)` steps of flow control. Across nodes, each of our steps also goes GPU → host slot → proxy thread → MPI → proxy thread → GPU. For large buffers, MPI stays flat at 4.2–4.7 GB/s because every byte crosses host memory, and PENNY passes it from about 4 MB.

Our ring reaches 11.8 GB/s bus bandwidth across nodes with 16 channels. That is about 94% of the 12.5 GB/s (100 Gb/s) the NIC reports, and about 70% of NCCL match (16.9 GB/s). NCCL's numbers across nodes (16.9 GB/s with `match`, 23.7 GB/s tuned) are above the reported link rate, which bus bandwidth should not exceed if every byte of the ring crosses the link. Either the virtual function reports a lower rate than the physical port carries, or NCCL moves fewer bytes over the network than the bus bandwidth formula assumes. We could not settle which with the time we had. With 1–4 channels it is limited by the same per-channel throughput as on one node, plus the proxy thread. The NIC counters (`port_xmit_data` on `mlx5_0`, `results/2node/nic_counters.txt`) show that each node sent the same ~5.1 GB for a 128 MB benchmark run with 1, 2, 4 or 8 channels, in both the default rank order and with `--map-by node`. That is consistent with each node's NIC carrying `1.5 N` (one ring crossing of `2 (P - 1) / P · N`) per all-reduce plus protocol overhead, so channels split the inter-node traffic without adding any. With `--map-by node`, the rank order alternates between the nodes, but our ring still crosses between them only twice (`penny_check` shows the ring 0 → 2 → 1 → 3 → 0), and the bandwidth is the same as in the default order (11.8 GB/s at 16 channels for both). Each of our nodes had only one NIC, so we could not show the other half of our Task 1D design, which spreads the channels' crossing points over different GPUs and NICs. On nodes with one NIC per GPU, that is where we would expect it to matter.

### Task 3B: distributed training

![loss curves](results/plots/loss_curves.png)

200 steps, batch 256 per rank, PENNY with its default 2 channels:

| | step time | all-reduce time per step (3 calls) |
|---|---|---|
| One node, `--comm nccl` | 11.25 ms | n/a (overlapped with backward) |
| One node, `--comm nccl-hook` | 13.17 ms | 3.17 ms |
| One node, `--comm penny` | 16.42 ms | 6.42 ms |
| Two nodes, `--comm nccl` | 10.83 ms | n/a (overlapped with backward) |
| Two nodes, `--comm nccl-hook` | 13.35 ms | 6.35 ms |
| Two nodes, `--comm penny` | 33.38 ms | 23.92 ms |

**Loss curves.** Mean absolute difference of the loss over the 200 steps:

| | nccl vs nccl-hook | nccl vs penny |
|---|---|---|
| One node | 0.050 (max 0.20) | 0.045 (max 0.21) |
| Two nodes | 0.000 (identical) | 0.047 (max 0.26) |

On one node, `penny` agrees with `nccl` as well as `nccl-hook` does. Across nodes, `nccl` and `nccl-hook` produce bit-identical losses: NCCL chose the same algorithm in both runs and added the gradients in the same order. PENNY is deterministic too (a second `penny` run across nodes gave an identical loss curve, `results/2node/penny-rerun.log`), so its difference from NCCL comes only from the different order of the floating-point additions. That difference grows from step to step, and it has the same size as the run-to-run difference between the two NCCL variants on one node.

As expected, most of a step is the forward and backward pass. `nccl` is fastest because it overlaps the all-reduce with the backward pass, and both hooks lose that overlap. Compared with `nccl-hook`, PENNY's all-reduce is 2.0× slower on one node and 3.8× slower across nodes. This agrees with Task 3A at the bucket sizes with 2 channels: on one node, 7.6 vs 18.6 GB/s at 25 MB. Across nodes, our 2-channel ring only reaches 2.9 GB/s, and the network path adds the proxy and host staging. Running the training with `--channels 16` should narrow the gap. We did not measure this.

Note: across nodes, training at first hung in PyTorch's rendezvous: `run_train.sh` sets `MASTER_ADDR` to `$(hostname)`, and the Lambda hostnames do not resolve from the other node. Setting `MASTER_ADDR` to the first node's private IP fixed it.

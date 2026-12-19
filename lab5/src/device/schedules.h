#pragma once

// The schedules of the all-reduce, for one channel
// In the ring, rank at index receives from index - 1 and sends to index + 1

#include "device.h"
#include "primitives.h"
#include <cstdint>

PENNY_DEVICE int64_t pennyMin(int64_t a, int64_t b) {
    return a < b ? a : b;
}

PENNY_DEVICE int64_t pennyMax(int64_t a, int64_t b) {
    return a > b ? a : b;
}

// The part of `count` elements that channel `channelId` handles.
PENNY_DEVICE void pennyChannelPart(int64_t count, int nChannels, int channelId, int64_t* offset,
                                   int64_t* partCount) {
    int64_t base = count / nChannels;
    int64_t extra = count % nChannels;
    *offset = channelId * base + pennyMin(channelId, extra);
    *partCount = base + (channelId < extra ? 1 : 0);
}

// Ring all-reduce (sum)
// The sum of each chunk accumulates around the ring one time and is then copied around the ring
template <typename T>
PENNY_DEVICE void pennyRingAllReduce(PennyPrims<T>* prims, int index, int nRanks, int64_t offset, int64_t count) {

    // Your code here (1C).
    const int64_t capacity = (int64_t)prims->slotElems() * nRanks;
    while (count > 0) {
        const int64_t roundCount = pennyMin(count, capacity);
        int chunk = index;
        for (int step = 0; step <= 2 * (nRanks - 1); ++step) {
            int64_t start, size;
            pennyChannelPart(roundCount, nRanks, chunk, &start, &size);
            start += offset;

            // reduce-scatter, then forward  completed sum to start all-gather
            if (step == 0) {
                prims->send(start, size);
            } else if (step < nRanks - 1) {
                prims->recvReduceSend(start, size);
            } else if (step == nRanks - 1) {
                prims->recvReduceCopySend(start, start, size);
            } else if (step < 2 * (nRanks - 1)) {
                prims->recvCopySend(start, size);
            } else {
                prims->recv(start, size);
            }
            if (*prims->aborted) return;

            // previous ring position sent this chunk's predecessor
            chunk = (chunk == 0) ? nRanks - 1 : chunk - 1;
        }
        offset += roundCount;
        count -= roundCount;
    }
}

// ============================================================================
// [2026-12-19] Part 2 (tree), step 4 -- ADDED: tree all-reduce (sum)
//   Two phases over the channel's part of the buffer, each in chunks of one
//   slot, so each phase is pipelined through the tree (nSlots chunks can be
//   in flight on each connection).
//   Up (reduce), with `up` = {children} -> {parent}:
//     leaf: send(input) | interior: recvReduceSend | root: recvReduceCopy
//     Only the root writes the output here, after it has read its input, so
//     an in-place call is safe.
//   Down (broadcast), with `down` = {parent} -> {children}, made with
//   input = output so that the root's send reads the finished sum:
//     root: send(output) | interior: recvCopySend | leaf: recv
//   Every rank computes the same chunk count from `count`, so both ends of
//   each connection do the same number of steps (0 for a count of 0).
// ============================================================================
template <typename T>
PENNY_DEVICE void pennyTreeUp(PennyPrims<T>* up, bool isRoot, bool isLeaf, int64_t offset,
                              int64_t count) {
    const int64_t chunk = up->slotElems();
    for (int64_t done = 0; done < count; done += chunk) {
        int64_t at = offset + done;
        int64_t n = pennyMin(chunk, count - done);
        if (isRoot) {
            up->recvReduceCopy(at, at, n);
        } else if (isLeaf) {
            up->send(at, n);
        } else {
            up->recvReduceSend(at, n);
        }
        if (*up->aborted) return;
    }
}

template <typename T>
PENNY_DEVICE void pennyTreeDown(PennyPrims<T>* down, bool isRoot, bool isLeaf, int64_t offset,
                                int64_t count) {
    const int64_t chunk = down->slotElems();
    for (int64_t done = 0; done < count; done += chunk) {
        int64_t at = offset + done;
        int64_t n = pennyMin(chunk, count - done);
        if (isRoot) {
            down->send(at, n);  // the input of `down` is the output buffer
        } else if (isLeaf) {
            down->recv(at, n);
        } else {
            down->recvCopySend(at, n);
        }
        if (*down->aborted) return;
    }
}
// ======================== end [2026-12-19] ==================================

template <typename T>
PENNY_DEVICE void pennyRunAllReduce(PennyDevComm* comm, const PennyDevWork* work, int channelId,
                                    int threadId, int threadCount, int* abortedShared) {
    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 2 -- CHANGED (body of pennyRunAllReduce)
    //   PennyPrims is now created inside the algorithm branch, because each
    //   algorithm passes its own peer lists to init(). The ring passes
    //   {ring->prev} -> {ring->next}; step 4 adds the tree branch here.
    // ========================================================================
    int64_t offset = 0;
    int64_t count = 0;
    pennyChannelPart((int64_t)work->count, comm->nChannels, channelId, &offset, &count);

    const T* input = (const T*)work->input;
    T* output = (T*)work->output;
    const PennyDevRing* ring = &comm->channels[channelId].ring;

    if (work->algorithm == pennyAlgoRing) {
        // Receive from the previous rank, send to the next rank
        PennyPrims<T> prims;
        prims.init(comm, channelId, threadId, threadCount, abortedShared, input, output,
                   &ring->prev, 1, &ring->next, 1);
        if (*abortedShared == 0) {
            pennyRingAllReduce(&prims, ring->index, comm->nRanks, offset, count);
        }
        prims.finish();
    }
    // ======================== end [2026-12-19] ==============================

    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 4 -- ADDED: the tree branch
    //   Two PennyPrims, one for each phase. Their connection sets do not
    //   overlap (the up phase receives from children and sends to the parent;
    //   the down phase the reverse), so their step counters never conflict.
    // ========================================================================
    else if (work->algorithm == pennyAlgoTree) {
        const PennyDevTree* tree = &comm->channels[channelId].tree;
        const bool isRoot = tree->parent < 0;
        const bool isLeaf = tree->nChildren == 0;
        const int nParent = isRoot ? 0 : 1;

        PennyPrims<T> up;
        up.init(comm, channelId, threadId, threadCount, abortedShared, input, output,
                tree->children, tree->nChildren, &tree->parent, nParent);
        PennyPrims<T> down;
        down.init(comm, channelId, threadId, threadCount, abortedShared, output, output,
                  &tree->parent, nParent, tree->children, tree->nChildren);

        if (*abortedShared == 0) pennyTreeUp(&up, isRoot, isLeaf, offset, count);
        if (*abortedShared == 0) pennyTreeDown(&down, isRoot, isLeaf, offset, count);
        up.finish();
        down.finish();
    }
    // ======================== end [2026-12-19] ==============================
}

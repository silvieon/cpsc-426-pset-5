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

template <typename T>
PENNY_DEVICE void pennyRunAllReduce(PennyDevComm* comm, const PennyDevWork* work, int channelId,
                                    int threadId, int threadCount, int* abortedShared) {
    PennyPrims<T> prims;
    prims.init(comm, channelId, threadId, threadCount, abortedShared, (const T*)work->input,
               (T*)work->output);

    int64_t offset = 0;
    int64_t count = 0;
    pennyChannelPart((int64_t)work->count, comm->nChannels, channelId, &offset, &count);

    const PennyDevRing* ring = &comm->channels[channelId].ring;
    if (*abortedShared == 0) {
        if (work->algorithm == pennyAlgoRing) {
            pennyRingAllReduce(&prims, ring->index, comm->nRanks, offset, count);
        }
    }
    prims.finish();
}

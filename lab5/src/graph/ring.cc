#include "ring.h"

#include <algorithm>
#include <map>

PennyResult pennyRingOrder(const std::vector<PennyPeerInfo>& peers, int channelId,
                           std::vector<int>* order) {
    if (order == nullptr || channelId < 0 || peers.empty()) return pennyInvalidArgument;

    // Your code here (1D). This version gives all channels the ring in rank order.

    // every rank has to build the same ring, regardless of peer discovery order
    std::map<int, std::vector<int>> ranksByNode;
    for (const auto& peer : peers) ranksByNode[peer.node].push_back(peer.rank);

    order->clear();
    order->reserve(peers.size());
    for (auto& entry : ranksByNode) {
        auto& ranks = entry.second;
        std::sort(ranks.begin(), ranks.end());
        // keep each node contiguous
        // change entry and exit GPUs per channel
        auto first = ranks.begin() + channelId % ranks.size();
        std::rotate(ranks.begin(), first, ranks.end());
        order->insert(order->end(), ranks.begin(), ranks.end());
    }
    return pennySuccess;
}

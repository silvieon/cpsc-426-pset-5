// Checks of the tree calculation. The test needs no GPU and no MPI launch.

// ============================================================================
// [2026-12-19] Part 2 (tree), step 1 -- NEW FILE
//   Checks pennyTreeLinks over 12 node shapes x 9 channels, both rank
//   numberings: symmetric parent/child links, one root (a leader of node
//   channelId % nNodes), no cycles, <= 2 local + <= 2 remote children,
//   nNodes - 1 inter-node edges between leaders, determinism, one worked
//   example ({4,4}, channel 1), and invalid arguments.
//   Registered in CMakeLists.txt and tests/run_tests.sh.
// ============================================================================

#include "tree.h"
#include "testUtil.h"

#include <cstdio>
#include <vector>

// With `interleave`, the ranks go to the nodes in turn.
static std::vector<PennyPeerInfo> makePeers(const std::vector<int>& nodeSizes, bool interleave) {
    std::vector<PennyPeerInfo> peers;
    std::vector<int> left = nodeSizes;
    int total = 0;
    for (int size : nodeSizes) total += size;
    int node = 0;
    for (int rank = 0; rank < total; ++rank) {
        while (left[node] == 0) node = (node + 1) % (int)left.size();
        peers.push_back({rank, node});
        left[node] -= 1;
        if (interleave) node = (node + 1) % (int)left.size();
    }
    return peers;
}

static void checkTree(const std::vector<int>& nodeSizes, bool interleave, int channelId) {
    std::vector<PennyPeerInfo> peers = makePeers(nodeSizes, interleave);
    int nRanks = (int)peers.size();
    int nodeCount = (int)nodeSizes.size();

    std::vector<PennyDevTree> trees(nRanks);
    for (int r = 0; r < nRanks; ++r) {
        EXPECT(pennyTreeLinks(peers, channelId, r, &trees[r]) == pennySuccess);
    }

    // The local rank of each rank: its position among the ranks of its node.
    std::vector<int> localRank(nRanks, 0);
    std::vector<int> nextLocal(nodeCount, 0);
    for (int r = 0; r < nRanks; ++r) localRank[r] = nextLocal[peers[r].node]++;
    auto isLeader = [&](int r) {
        return localRank[r] == channelId % nodeSizes[peers[r].node];
    };

    int roots = 0;
    int root = -1;
    int crossings = 0;
    for (int r = 0; r < nRanks; ++r) {
        const PennyDevTree& t = trees[r];
        EXPECT(t.nChildren >= 0 && t.nChildren <= PENNY_TREE_MAX_CHILDREN);
        if (t.nChildren < 0 || t.nChildren > PENNY_TREE_MAX_CHILDREN) return;

        if (t.parent == -1) {
            roots += 1;
            root = r;
        } else {
            EXPECT(t.parent >= 0 && t.parent < nRanks && t.parent != r);
            if (t.parent < 0 || t.parent >= nRanks) return;
            // The parent lists this rank as a child
            int found = 0;
            for (int k = 0; k < trees[t.parent].nChildren; ++k) {
                found += trees[t.parent].children[k] == r;
            }
            EXPECT(found == 1);
            // The tree leaves a node only from a leader, to a leader
            if (peers[t.parent].node != peers[r].node) {
                crossings += 1;
                EXPECT(isLeader(r));
                EXPECT(isLeader(t.parent));
            }
        }

        int localChildren = 0;
        int remoteChildren = 0;
        for (int k = 0; k < t.nChildren; ++k) {
            int child = t.children[k];
            EXPECT(child >= 0 && child < nRanks && child != r);
            if (child < 0 || child >= nRanks) return;
            EXPECT(trees[child].parent == r);
            if (peers[child].node == peers[r].node) {
                EXPECT(remoteChildren == 0);  // local children come first
                localChildren += 1;
            } else {
                remoteChildren += 1;
            }
        }
        EXPECT(localChildren <= 2);
        EXPECT(remoteChildren <= 2);
        if (!isLeader(r)) EXPECT(remoteChildren == 0);
    }

    // One root, a leader of a node that changes with the channel
    EXPECT(roots == 1);
    if (root >= 0) {
        EXPECT(isLeader(root));
        EXPECT(peers[root].node == channelId % nodeCount);
    }
    EXPECT(crossings == nodeCount - 1);

    // No cycle: each rank reaches the root in fewer than nRanks steps
    for (int r = 0; r < nRanks; ++r) {
        int at = r;
        int hops = 0;
        while (at != -1 && hops < nRanks) {
            at = trees[at].parent;
            hops += 1;
        }
        EXPECT(at == -1);
    }
}

int main() {
    const std::vector<std::vector<int>> shapes = {
        {2}, {3}, {8}, {1, 1}, {2, 2}, {4, 4}, {8, 8}, {4, 4, 4}, {4, 2, 3}, {1, 8},
        {8, 8, 8, 8}, {2, 2, 2, 2, 2, 2, 2}};
    for (const std::vector<int>& shape : shapes) {
        for (int channel = 0; channel < 9; ++channel) {
            checkTree(shape, false, channel);
            checkTree(shape, true, channel);
        }
    }

    // The same tree on each call
    std::vector<PennyPeerInfo> peers = makePeers({4, 4}, false);
    PennyDevTree a = {}, b = {};
    EXPECT(pennyTreeLinks(peers, 1, 2, &a) == pennySuccess);
    EXPECT(pennyTreeLinks(peers, 1, 2, &b) == pennySuccess);
    EXPECT(a.parent == b.parent && a.nChildren == b.nChildren);

    // Channel 1 on 2 nodes of 4: the ring is {1, 2, 3, 0, 5, 6, 7, 4}, and the root
    // is the leader of node 1, rank 5. Rank 5 has local children 6, 7 and the leader 1.
    PennyDevTree t = {};
    EXPECT(pennyTreeLinks(peers, 1, 5, &t) == pennySuccess);
    EXPECT(t.parent == -1);
    EXPECT(t.nChildren == 3);
    EXPECT(t.children[0] == 6 && t.children[1] == 7 && t.children[2] == 1);
    EXPECT(pennyTreeLinks(peers, 1, 1, &t) == pennySuccess);
    EXPECT(t.parent == 5 && t.nChildren == 2 && t.children[0] == 2 && t.children[1] == 3);
    EXPECT(pennyTreeLinks(peers, 1, 0, &t) == pennySuccess);
    EXPECT(t.parent == 2 && t.nChildren == 0);

    EXPECT(pennyTreeLinks(peers, 0, 0, nullptr) == pennyInvalidArgument);
    EXPECT(pennyTreeLinks(peers, -1, 0, &t) == pennyInvalidArgument);
    EXPECT(pennyTreeLinks(peers, 0, 8, &t) == pennyInvalidArgument);
    EXPECT(pennyTreeLinks({}, 0, 0, &t) == pennyInvalidArgument);

    if (testFailures == 0) {
        printf(TEST_PASS_TEXT " test_tree\n");
        return 0;
    }
    printf(TEST_FAIL_TEXT " test_tree: %d failed checks\n", testFailures);
    return 1;
}
// ======================== end [2026-12-19] ==================================

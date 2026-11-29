// Standalone verification of the 30-site graph-state layout in the representation notes.
// Compile with c++ -std=c++20 -O3 scripts/verify_layout_witness.cpp -o /tmp/verify_layout
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using Mask = std::uint32_t;
constexpr unsigned n = 30;
constexpr Mask all = (Mask{1} << n) - 1;
constexpr Mask weak_half = 195348436;

// Bit j of row i is one exactly when the graph has edge {i,j}.
constexpr std::array<Mask, n> rows = {
    565803200,445333104,57085864,672260580,948709634,764128462,
    427460779,935694957,426956316,811800966,1036253478,163419767,
    915517315,1044796475,307668233,739073512,730373807,405038950,
    1006823572,88180851,954227017,982649669,664299460,225516723,
    852037093,90271878,46970016,280472954,154564562,24491705
};
constexpr std::array<unsigned, n> order = {
    20,19,18,17,16,15,10,9,7,2,1,0,8,5,3,14,4,6,11,12,13,21,22,23,24,25,26,27,28,29
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// XOR elimination over F₂ in the adjacency block with rows in s, columns outside s.
unsigned cut_rank(Mask s) {
    std::array<Mask, n> basis{};
    unsigned dimension = 0;
    for (Mask rest = s; rest != 0; rest &= rest - 1) {
        Mask row = rows[std::countr_zero(rest)] & (all ^ s);
        while (row) {
            auto& pivot = basis[std::countr_zero(row)];
            if (pivot == 0) {
                pivot = row;
                ++dimension;
                break;
            }
            row ^= pivot;
        }
    }
    return dimension;
}
}

int main() {
    for (unsigned i = 0; i < n; ++i) {
        require((rows[i] & ~all) == 0 && !(rows[i] & (Mask{1} << i)), "invalid row");
        for (unsigned j = 0; j < i; ++j)
            require(((rows[i] >> j) & 1) == ((rows[j] >> i) & 1), "asymmetric edge");
    }

    // Enumerate 15-site subsets omitting the last vertex, once per complementary pair.
    std::uint64_t pairs = 0, weak_pairs = 0;
    for (Mask s = (Mask{1} << (n / 2)) - 1; s < (Mask{1} << (n - 1));) {
        unsigned r = cut_rank(s);
        if (r <= 10) {
            require(s == weak_half && r == 10, "unexpected weak bisection");
            ++weak_pairs;
        }
        ++pairs;
        Mask lowest = s & -s;
        Mask carry = s + lowest;
        s = carry | (((carry ^ s) >> 2) / lowest);
    }
    require(pairs == 77558760 && weak_pairs == 1, "bisection count mismatch");

    // Reverse the order if necessary to put weak_half first. Its 14-site
    // predecessor deletes one of these vertices, and every such deletion costs 11.
    for (Mask rest = weak_half; rest; rest &= rest - 1)
        require(cut_rank(weak_half ^ (Mask{1} << std::countr_zero(rest))) == 11,
                "unexpected predecessor rank");

    Mask prefix = 0;
    unsigned width = 0;
    for (unsigned i : order) {
        require(i < n && !(prefix & (Mask{1} << i)), "invalid vertex order");
        prefix |= Mask{1} << i;
        width = std::max(width, cut_rank(prefix));
    }
    require(prefix == all && width == 11, "upper-bound order failed");
    std::cout << pairs << " bisections up to complement; one rank-10 pair; "
              << "all 15 predecessors of the designated half have rank 11; "
              << "the supplied order attains width 11.\n";
}

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fm9gv::compat {
namespace sha256_detail {

class Sha256 {
public:
    void Update(const unsigned char *data, size_t count) {
        bytes_ += count;
        for (size_t index = 0; index < count; ++index) { Push(data[index]); }
    }

    std::string Finish() {
        const uint64_t bits = bytes_ * uint64_t{8};
        Push(0x80);
        while (used_ != 56) { Push(0); }
        for (int shift = 56; shift >= 0; shift -= 8) { Push(static_cast<unsigned char>(bits >> shift)); }
        std::ostringstream output;
        output << std::hex << std::setfill('0');
        for (const auto word : state_) { output << std::setw(8) << word; }
        return output.str();
    }

private:
    static uint32_t Rotate(uint32_t value, unsigned count) { return (value >> count) | (value << (32 - count)); }

    void Push(unsigned char value) {
        block_[used_++] = value;
        if (used_ == block_.size()) {
            Compress();
            used_ = 0;
        }
    }

    void Compress() {
        static constexpr std::array<uint32_t, 64> constants = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        std::array<uint32_t, 64> words{};
        for (size_t index = 0; index < 16; ++index) {
            const size_t offset = index * 4;
            words[index] = (uint32_t{block_[offset]} << 24) | (uint32_t{block_[offset + 1]} << 16)
                         | (uint32_t{block_[offset + 2]} << 8) | uint32_t{block_[offset + 3]};
        }
        for (size_t index = 16; index < words.size(); ++index) {
            const auto left = words[index - 15];
            const auto right = words[index - 2];
            const auto sigma0 = Rotate(left, 7) ^ Rotate(left, 18) ^ (left >> 3);
            const auto sigma1 = Rotate(right, 17) ^ Rotate(right, 19) ^ (right >> 10);
            words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
        }
        auto a = state_[0];
        auto b = state_[1];
        auto c = state_[2];
        auto d = state_[3];
        auto e = state_[4];
        auto f = state_[5];
        auto g = state_[6];
        auto h = state_[7];
        for (size_t index = 0; index < words.size(); ++index) {
            const auto sigma1 = Rotate(e, 6) ^ Rotate(e, 11) ^ Rotate(e, 25);
            const auto choose = (e & f) ^ (~e & g);
            const auto first = h + sigma1 + choose + constants[index] + words[index];
            const auto sigma0 = Rotate(a, 2) ^ Rotate(a, 13) ^ Rotate(a, 22);
            const auto majority = (a & b) ^ (a & c) ^ (b & c);
            const auto second = sigma0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + first;
            d = c;
            c = b;
            b = a;
            a = first + second;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_ = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    std::array<unsigned char, 64> block_{};
    size_t used_ = 0;
    uint64_t bytes_ = 0;
};

}

inline std::string Sha256File(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot hash input file: " + path);
    }
    sha256_detail::Sha256 digest;
    std::array<unsigned char, 65536> buffer{};
    while (input) {
        input.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        digest.Update(buffer.data(), static_cast<size_t>(input.gcount()));
    }
    if (!input.eof()) {
        throw std::runtime_error("Cannot finish hashing input file: " + path);
    }
    return digest.Finish();
}

}

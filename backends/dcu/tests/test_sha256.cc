#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <utility>

#include "fm9gv/sha256.h"

int main() {
    const std::array<std::pair<std::string, std::string>, 3> vectors = {{
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
    }};
    for (const auto &[input, expected] : vectors) {
        fm9gv::compat::sha256_detail::Sha256 digest;
        for (size_t offset = 0; offset < input.size(); offset += 113) {
            const size_t count = std::min(size_t{113}, input.size() - offset);
            digest.Update(reinterpret_cast<const unsigned char *>(input.data() + offset), count);
        }
        if (digest.Finish() != expected) {
            std::cerr << "SHA256 known vector failed: bytes=" << input.size() << '\n';
            return 1;
        }
    }
    std::cout << "SHA256 known vectors passed (empty, abc, million-a)\n";
    return 0;
}

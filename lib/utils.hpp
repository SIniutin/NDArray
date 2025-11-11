#ifndef UTILS_HPP
#define UTILS_HPP

#include <type_traits>
#include <array>
#include <cstddef>
#include <stdexcept>

template <typename U, std::size_t N>
inline std::array<U, N - 1> tail(const std::array<U, N>& a) {
    std::array<U, N - 1> r{};
    for (std::size_t i = 1; i < N; ++i)
        r[i - 1] = a[i];
    return r;
}

template <std::size_t N>
inline std::array<std::ptrdiff_t, N> make_strides_row_major(const std::array<std::size_t, N>& shape) {
    std::array<std::ptrdiff_t, N> st{};
    std::ptrdiff_t s = 1;
    for (std::size_t d = N; d-- > 0;) {
        st[d] = s;
        s *= static_cast<std::ptrdiff_t>(shape[d]);
    }
    return st;
}

template <std::size_t N>
inline std::size_t product(const std::array<std::size_t, N>& shape) {
    std::size_t p = 1;
    for (auto v : shape)
        p *= v;
    return p;
}

#endif

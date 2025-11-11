#ifndef INIT_NDARRAY_HPP
#define INIT_NDARRAY_HPP

#include "utils.hpp"
#include <initializer_list>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

template <typename T, std::size_t N>
struct il_type {
    static_assert(N > 1, "il_type<T,N>: N must be > 1");
    using type = std::initializer_list<typename il_type<T, N - 1>::type>;
};

template <typename T>
struct il_type<T, 1> {
    using type = std::initializer_list<T>;
};

template <typename T>
struct il_type<T, 0> {
    using type = T;
};

template <typename T, std::size_t N>
using il_type_t = typename il_type<T, N>::type;

template <typename X>
struct is_init_list : std::false_type {};
template <typename Y>
struct is_init_list<std::initializer_list<Y>> : std::true_type {
    using value_type = Y;
};

template <std::size_t N>
inline constexpr bool equal_suffix(const std::array<std::size_t, N>& a,
                                    const std::array<std::size_t, N>& b,
                                    std::size_t from) noexcept {
    for (std::size_t i = from; i < N; ++i)
        if (a[i] != b[i]) return false;
    return true;
}

template <typename L, std::size_t N>
inline void infer_shape_any(const std::initializer_list<L>& level,
                            std::array<std::size_t, N>& shape,
                            std::size_t d) {
    static_assert(N >= 1, "N must be >= 1");

    shape[d] = level.size();

    if constexpr (is_init_list<L>::value) {
        using Sub = typename is_init_list<L>::value_type;
        if (level.size() == 0) {
            for (std::size_t k = d + 1; k < N; ++k) shape[k] = 0;
            return;
        }

        auto it = level.begin();
        infer_shape_any<Sub, N>(*it, shape, d + 1);

        std::array<std::size_t, N> tmp{};
        for (++it; it != level.end(); ++it) {
            tmp = shape;
            infer_shape_any<Sub, N>(*it, tmp, d + 1);
            if (!equal_suffix(shape, tmp, d + 1))
                throw std::invalid_argument("ragged initializer_list (non-rectangular)");
        }
    } else {
        if (d + 1 != N)
            throw std::invalid_argument("initializer_list depth does not match N");
    }
}

template <typename T, std::size_t N>
inline std::array<std::size_t, N> infer_shape(const il_type_t<T, N>& il) {
    std::array<std::size_t, N> shape{};
    if constexpr (N == 0) return shape;
    if constexpr (N == 1) return 1;
    infer_shape_any(il, shape, 0);
    return shape;
}

template <typename L, typename T>
inline void flatten_any(const std::initializer_list<L>& level, T* out, std::size_t& i) {
    if constexpr (is_init_list<L>::value) {
        using Sub = typename is_init_list<L>::value_type;
        for (const auto& sub : level)
            flatten_any<Sub, T>(sub, out, i);
    } else {
        for (const auto& v : level) {
            ::new (static_cast<void*>(out + i)) T(v);
            ++i;
        }
    }
}

template <typename T, std::size_t N>
inline void flatten(const il_type_t<T, N>& il, T* out, std::size_t total) {
    std::size_t i = 0;
    try {
        flatten_any(il, out, i);
        if (i != total)
            throw std::invalid_argument("initializer_list size mismatch");
    } catch (...) {
        while (i) {
            --i;
            (out + i)->~T();
        }
        throw;
    }
}

#endif

#ifndef ABSTRACTNDARRAY_HPP
#define ABSTRACTNDARRAY_HPP

#include "NDArrayIterator.hpp"
#include "init.hpp"
#include "utils.hpp"
#include <initializer_list>
#include <type_traits>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdexcept>

template <class T, std::size_t N>
class NDArrayView;
template <class T, std::size_t N>
using NDArrayConstView = NDArrayView<const T, N>;

template <typename T, std::size_t N>
struct NDStorage {
    using element_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using shape_type = std::array<size_type, N>;
    using stride_type = std::array<difference_type, N>;

    element_type* m_data = nullptr;
    shape_type m_shape{};
    stride_type m_stride{};
    size_type m_total = 0;

    NDStorage() = default;
    NDStorage(T* data, const shape_type& shape, const stride_type& stride)
        : m_data(data), m_shape(shape), m_stride(stride), m_total(product(shape)) {}

    explicit NDStorage(const shape_type& shape)
        : m_data(nullptr), m_shape(shape), m_stride(make_strides_row_major(shape)) {
        this->m_total = product(this->m_shape);
    }
};

template <typename T, std::size_t N>
class AbstractNDArray : public NDStorage<T, N> {
    using Base = NDStorage<T, N>;

public:
    using typename Base::difference_type;
    using typename Base::element_type;
    using typename Base::shape_type;
    using typename Base::size_type;
    using typename Base::stride_type;

    using view = NDArrayView<std::remove_const_t<T>, (N == 0 ? 0 : N - 1)>;
    using const_view = NDArrayView<const T, (N == 0 ? 0 : N - 1)>;

    using iterator = NDArrayIterator<std::remove_const_t<T>, N>;
    using const_iterator = NDArrayIterator<const std::remove_const_t<T>, N>;

    AbstractNDArray() = default;
    using Base::Base;

    size_type dim() const noexcept { return N; }

    size_type count() const noexcept {
        if constexpr (N == 0)
            return 1;
        else if constexpr (N == 1)
            return this->m_shape[0];
        else
            return this->m_shape[0];
    }

    size_type total_count() const noexcept { return this->m_total; }

    const shape_type& shape() const noexcept { return this->m_shape; }
    const stride_type& strides() const noexcept { return this->m_stride; }
    const element_type* data() const noexcept { return this->m_data; }
    element_type* data() noexcept { return this->m_data; }

    view at(std::initializer_list<size_type> indexes) const {
        if constexpr (N == 0) {
            if (!indexes.empty()) throw std::out_of_range("scalar access with index");
            return view{this->m_data};
        } else {
            if (indexes.size() != 1) throw std::out_of_range("AbstractNDArray::at expects 1 index at top dim");
            size_type i = *indexes.begin();
            if (i >= this->count()) throw std::out_of_range("index out of range");
            auto* sub = this->m_data + static_cast<difference_type>(i) * this->m_stride[0];
            return view{sub, tail(this->m_shape), tail(this->m_stride)};
        }
    }
};

#endif

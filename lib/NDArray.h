
#ifndef NDARRAY_H
#define NDARRAY_H

#include "AbstractNDArray.hpp"
#include "NDArrayIterator.hpp"
#include "NDArrayView.hpp"
#include "init.hpp"
#include "utils.hpp"
#include <memory>

template <typename T, std::size_t N>
class NDArray : public AbstractNDArray<T, N> {
    using Base = AbstractNDArray<T, N>;

public:
    using typename Base::element_type;
    using typename Base::shape_type;
    using typename Base::size_type;

    NDArray() = default;
    using Base::Base;

    explicit NDArray(const shape_type& shape) : Base(shape) { allocate_and_default_construct_(); }

    NDArray(const shape_type& shape, const T& fill) : Base(shape) { allocate_and_fill_(fill); }

    NDArray(const shape_type& shape, const T* src) : Base(shape) { allocate_and_copy_from_(src); }

    NDArray(const NDArray& rhs) : Base() { allocate_and_copy_from_(rhs.data()); }

    NDArray(NDArray&& other) noexcept : Base() {
        this->m_data = other.m_data;
        this->m_shape = other.m_shape;
        this->m_stride = other.m_stride;
        this->m_total = other.m_total;

        other.m_data = nullptr;
        other.m_total = 0;
    }

    NDArray& operator=(const NDArray& rhs) {
        if (this != &rhs) {
            NDArray tmp(rhs);
            this->swap(tmp);
        }
        return *this;
    }

    NDArray& operator=(NDArray&& other) noexcept {
        if (this != &other) {
            this->destroy_and_deallocate_();
            this->m_data = other.m_data;
            this->m_shape = other.m_shape;
            this->m_stride = other.m_stride;
            this->m_total = other.m_total;

            other.m_data = nullptr;
            other.m_shape = {};
            other.m_stride = {};
            other.m_total = 0;
        }
        return *this;
    }

    template <typename... Ds>
    explicit NDArray(Ds... dims) : NDArray(shape_type{static_cast<size_type>(dims)...}) {
        static_assert(sizeof...(Ds) == N, "dimension count mismatch");
    }

    explicit NDArray(const NDArrayView<const T, N>& v) : NDArray(v.shape()) {
        for (size_type i = 0; i < this->m_total; ++i) {
            ::new (static_cast<void*>(this->m_data + i)) T(v.begin()[i]);
        }
    }

    explicit NDArray(const NDArrayView<T, N>& v) : NDArray(static_cast<const NDArrayView<const T, N>&>(v)) {}

    ~NDArray() { destroy_and_deallocate_(); }

    template <class It, typename = std::enable_if_t<(N == 1)>>
    NDArray(It first, It last) : NDArray(shape_type{static_cast<size_type>(last - first)}) {
        size_type i = 0;
        try {
            for (; first != last; ++first, ++i)
                ::new (static_cast<void*>(this->m_data + i)) T(*first);
        } catch (...) {
            while (i) {
                --i;
                this->m_data[i].~T();
            }
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }

    template <class It>
    NDArray(It first, It last, const shape_type& shape) : NDArray(shape) {
        if (static_cast<size_type>(last - first) != this->m_total)
            throw std::invalid_argument("NDArray(It,It,shape): range size != product(shape)");

        size_type i = 0;
        try {
            for (; first != last; ++first, ++i)
                ::new (static_cast<void*>(this->m_data + i)) T(*first);
        } catch (...) {
            while (i) {
                --i;
                this->m_data[i].~T();
            }
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }

    using init_list_t = il_type_t<T, N>;
    explicit NDArray(const init_list_t& il) : Base(infer_shape<T, N>(il)) {
        this->m_data = static_cast<T*>(::operator new[](this->m_total * sizeof(T)));
        try {
            flatten<T, N>(il, this->m_data, this->m_total);
        } catch (...) {
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }


    NDArrayView<T, N> view() noexcept { return {this->m_data, this->m_shape, this->m_stride}; }
    NDArrayView<const T, N> view() const noexcept { return {this->m_data, this->m_shape, this->m_stride}; }

private:
    void allocate_and_default_construct_() {
        this->m_data = static_cast<T*>(::operator new[](this->m_total * sizeof(T)));
        size_type i = 0;
        try {
            for (; i < this->m_total; ++i)
                ::new (static_cast<void*>(this->m_data + i)) T();
        } catch (...) {
            while (i) {
                --i;
                this->m_data[i].~T();
            }
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }

    void allocate_and_fill_(const T& fill) {
        this->m_data = static_cast<T*>(::operator new[](this->m_total * sizeof(T)));
        size_type i = 0;
        try {
            for (; i < this->m_total; ++i)
                ::new (static_cast<void*>(this->m_data + i)) T(fill);
        } catch (...) {
            while (i) {
                --i;
                this->m_data[i].~T();
            }
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }

    void allocate_and_copy_from_(const T* src) {
        this->m_data = static_cast<T*>(::operator new[](this->m_total * sizeof(T)));
        size_type i = 0;
        try {
            for (; i < this->m_total; ++i)
                ::new (static_cast<void*>(this->m_data + i)) T(src[i]);
        } catch (...) {
            while (i) {
                --i;
                this->m_data[i].~T();
            }
            ::operator delete[](this->m_data);
            this->m_data = nullptr;
            throw;
        }
    }

    void destroy_and_deallocate_() noexcept {
        if (!this->m_data)
            return;
        for (size_type i = 0; i < this->m_total; ++i)
            this->m_data[i].~T();
        ::operator delete[](this->m_data);
        this->m_data = nullptr;
    }
};

#endif

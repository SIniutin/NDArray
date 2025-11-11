#ifndef NDARRAY_ITERATOR_HPP
#define NDARRAY_ITERATOR_HPP

#include <array>
#include <iterator>

#include "utils.hpp"

template <typename T, std::size_t N>
class NDArrayView;


template< typename T, std::size_t N >
class NDArrayIterator
{
	static_assert(N > 1, "Use the specialization NDArrayIterator<T,1> for 1D");

  private:
	T* ptr;
	std::array< std::size_t, N > m_shape;
	std::array< std::size_t, N > m_strides;
	std::size_t m_index{};

  public:
	using value_type = NDArrayView< T, N - 1 >;
	using difference_type = std::ptrdiff_t;
	using pointer = NDArrayView< T, N - 1 >*;
	using reference = NDArrayView< T, N - 1 >;
	using iterator_category = std::random_access_iterator_tag;
	using iterator_concept = std::contiguous_iterator_tag;

	NDArrayIterator() = delete;

	NDArrayIterator(
		T* p, 
		const std::array< std::size_t, N >& shape, 
		const std::array< std::size_t, N >& strides, 
		std::size_t index = 0) :
		ptr(p), m_shape(shape), m_strides(strides), m_index(index) {};
	// ++ + += == < <= [] * -- - -= != > >= = ->

	reference operator*() const {
        return value_type{
            ptr + static_cast<std::ptrdiff_t>(m_index) * m_strides[0],
            tail(m_shape),
            make_strides_row_major(m_strides)
        };
    }
	pointer operator->() const {
        return &value_type{
            ptr + static_cast<std::ptrdiff_t>(m_index) * m_strides[0],
            tail(m_shape),
            make_strides_row_major(m_strides)
        };
    }
	reference operator[](difference_type n) const {
        return value_type{
            ptr + static_cast<std::ptrdiff_t>(m_index + n) * m_strides[0],
            tail(m_shape),
            make_strides_row_major(m_strides)
        };
    }

	NDArrayIterator& operator++()
	{
		++m_index;
		return *this;
	}
	NDArrayIterator operator++(int)
	{
		auto tmp = *this;
		++m_index;
		return tmp;
	}
	NDArrayIterator& operator--()
	{
		--m_index;
		return *this;
	}
	NDArrayIterator operator--(int)
	{
		auto tmp = *this;
		--m_index;
		return tmp;
	}

	NDArrayIterator& operator+=(difference_type n)
	{
		m_index += n;
		return *this;
	}
	NDArrayIterator& operator-=(difference_type n)
	{
		m_index -= n;
		return *this;
	}
	NDArrayIterator operator+(difference_type n) const { return NDArrayIterator(ptr, m_shape, m_strides, m_index+n); }
    NDArrayIterator operator-(difference_type n) const { return NDArrayIterator(ptr, m_shape, m_strides, m_index-n); }
	difference_type operator-(const NDArrayIterator& other) const { return m_index - other.m_index; }

	bool operator==(const NDArrayIterator& other) const { return ptr==other.ptr && m_index==other.m_index; }
    bool operator!=(const NDArrayIterator& other) const { return !(*this==other); }
	bool operator<(const NDArrayIterator& other) const { return m_index < other.m_index; }
	bool operator>(const NDArrayIterator& other) const { return m_index > other.m_index; }
	bool operator<=(const NDArrayIterator& other) const { return m_index <= other.m_index; }
	bool operator>=(const NDArrayIterator& other) const { return m_index >= other.m_index; }

	NDArrayIterator& operator=(const NDArrayIterator& other) = default;
	~NDArrayIterator() = default;
};

template< typename T >
class NDArrayIterator< T, 1 >
{
  private:
	T* ptr {nullptr};

  public:
	using value_type = T;
	using difference_type = std::ptrdiff_t;
	using pointer = T*;
	using reference = T&;
	using iterator_category = std::random_access_iterator_tag;
	using iterator_concept = std::contiguous_iterator_tag;

	NDArrayIterator() = delete;
	NDArrayIterator(T* p = nullptr) : ptr(p) {};
	// ++ + += == < <= [] * -- - -= != > >= = ->

	reference operator*() const { return *ptr; }
	pointer operator->() const { return ptr; }
	reference operator[](difference_type n) const { return *(ptr + n); }

	NDArrayIterator& operator++()
	{
		++ptr;
		return *this;
	}
	NDArrayIterator operator++(int)
	{
		auto tmp = *this;
		++ptr;
		return tmp;
	}
	NDArrayIterator& operator--()
	{
		--ptr;
		return *this;
	}
	NDArrayIterator operator--(int)
	{
		auto tmp = *this;
		--ptr;
		return tmp;
	}

	NDArrayIterator& operator+=(difference_type n)
	{
		ptr += n;
		return *this;
	}
	NDArrayIterator& operator-=(difference_type n)
	{
		ptr -= n;
		return *this;
	}
	NDArrayIterator operator+(difference_type n) const { return NDArrayIterator(ptr + n); }
	NDArrayIterator operator-(difference_type n) const { return NDArrayIterator(ptr - n); }
	difference_type operator-(const NDArrayIterator& other) const { return ptr - other.ptr; }

	bool operator==(const NDArrayIterator& other) const { return ptr == other.ptr; }
	bool operator!=(const NDArrayIterator& other) const { return ptr != other.ptr; }
	bool operator<(const NDArrayIterator& other) const { return ptr < other.ptr; }
	bool operator>(const NDArrayIterator& other) const { return ptr > other.ptr; }
	bool operator<=(const NDArrayIterator& other) const { return ptr <= other.ptr; }
	bool operator>=(const NDArrayIterator& other) const { return ptr >= other.ptr; }

	NDArrayIterator& operator=(const NDArrayIterator& other) = default;
	~NDArrayIterator() = default;
};

#endif

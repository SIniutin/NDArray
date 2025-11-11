#ifndef NDARRAYVIEW_HPP
#define NDARRAYVIEW_HPP

#include "AbstractNDArray.hpp"
#include "utils.hpp"
#include <type_traits>

#include <array>
#include <cstddef>
#include <stdexcept>

template< class T, std::size_t N >
class NDArrayView : public AbstractNDArray< T, N >
{
	using Base = AbstractNDArray< T, N >;

  public:
	using typename Base::difference_type;
	using typename Base::shape_type;
	using typename Base::size_type;
	using typename Base::stride_type;

	NDArrayView() = default;

	NDArrayView(T* data, const shape_type& shape, const stride_type& stride) : Base(data, shape, stride) {}

	NDArrayView(const NDArrayView&) = default;
	NDArrayView& operator=(const NDArrayView&) = default;
	NDArrayView(NDArrayView&&) = default;
	NDArrayView& operator=(NDArrayView&&) = default;
	~NDArrayView() = default;

	template< class Owner >
	explicit NDArrayView(Owner& own) : Base(own.data(), own.shape(), make_strides_row_major(own.shape()))
	{
	}

	template< class It >
	NDArrayView(It first, It last, const shape_type& shape) :
		NDArrayView(std::to_address(first), shape, make_strides_row_major(shape))
	{
		if (static_cast< std::size_t >(last - first) != this->m_total)
			throw std::invalid_argument("NDArrayView: wrong iterator range for shape");
	}
};
template< class T >
class NDArrayView< T, 0 > : public AbstractNDArray< T, 0 >
{
  public:
	using Base = AbstractNDArray< T, 0 >;
	using Base::Base;

	operator T&() noexcept { return *this->m_data; }
	operator const T &() const noexcept { return *this->m_data; }

	NDArrayView& operator=(const T& value) noexcept
	{
		*this->m_data = value;
		return *this;
	}
};

#endif

#ifndef TEST_ASSERT_HPP
#define TEST_ASSERT_HPP

/**
 * @file test_assert.hpp
 * @brief Test assertion macro that remains active in Release builds.
 *
 * Standard <cassert> is compiled out by NDEBUG (set automatically by
 * CMake's Release configuration on MSVC).  TEST_ASSERT always executes,
 * so CTest results are meaningful in every build configuration.
 */

#include <iostream>
#include <cstdlib>

#define TEST_ASSERT(expr) \
    do { \
        if (!(expr)) { \
            std::cerr << "ASSERTION FAILED: " << #expr \
                      << "\n  File: " << __FILE__ \
                      << "\n  Line: " << __LINE__ << std::endl; \
            std::exit(1); \
        } \
    } while (0)

#endif // TEST_ASSERT_HPP

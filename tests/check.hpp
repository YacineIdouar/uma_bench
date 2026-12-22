#pragma once

#include <cstdio>
#include <exception>
#include <string>

inline int failures = 0;

#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #condition);                                                \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

#define CHECK_THROWS(expression)                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        bool thrown = false;                                                                                           \
        try                                                                                                            \
        {                                                                                                              \
            (void)(expression);                                                                                        \
        }                                                                                                              \
        catch (const std::exception&)                                                                                  \
        {                                                                                                              \
            thrown = true;                                                                                             \
        }                                                                                                              \
        if (!thrown)                                                                                                   \
        {                                                                                                              \
            std::printf("%s:%d: no exception from %s\n", __FILE__, __LINE__, #expression);                             \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

constexpr int skipped = 77; // what CTest expects from a test that this machine cannot run

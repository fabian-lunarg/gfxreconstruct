/*
** Copyright (c) 2026 LunarG, Inc.
**
** Permission is hereby granted, free of charge, to any person obtaining a
** copy of this software and associated documentation files (the "Software"),
** to deal in the Software without restriction, including without limitation
** the rights to use, copy, modify, merge, publish, distribute, sublicense,
** and/or sell copies of the Software, and to permit persons to whom the
** Software is furnished to do so, subject to the following conditions:
**
** The above copyright notice and this permission notice shall be included in
** all copies or substantial portions of the Software.
**
** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
** IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
** FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
** AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
** LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
** FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
** DEALINGS IN THE SOFTWARE.
*/

#include <catch2/catch.hpp>

#include "decode/vulkan_resolved_locations.h"
#include "format/format.h"
#include "util/base64.h"

#include "nlohmann/json.hpp"

#include <cstring>
#include <string>
#include <vector>

using namespace gfxrecon;

static format::ResourceValueRange
MakeRange(uint64_t                  offset,
          uint32_t                  count,
          uint32_t                  stride,
          format::ResourceValueType type = format::ResourceValueType::kBufferDeviceAddress)
{
    return { offset, format::kNullHandleId, count, stride, static_cast<uint32_t>(type) };
}

static nlohmann::json MakeEntry(format::HandleId buffer_id, const std::vector<format::ResourceValueRange>& ranges)
{
    std::vector<uint8_t> bytes(ranges.size() * sizeof(format::ResourceValueRange));
    std::memcpy(bytes.data(), ranges.data(), bytes.size());
    return { { "buffer", buffer_id }, { "ranges", util::Base64Encode(bytes) } };
}

static std::string MakeAnnotation(const nlohmann::json& entries)
{
    nlohmann::json operation;
    operation[format::kOperationAnnotationResolvedLocations] = entries;
    return operation.dump();
}

TEST_CASE("IsResolvedAddress finds single values and arrays", "[resolved_locations]")
{
    const decode::ResolvedLocations locations = {
        MakeRange(16, 1, 0),
        MakeRange(100, 3, 24),
        MakeRange(400, 1, 0, format::ResourceValueType::kShaderGroupHandle),
        MakeRange(500, 0, 8),
    };

    REQUIRE(decode::IsResolvedAddress(locations, 16));
    REQUIRE(decode::IsResolvedAddress(locations, 100));
    REQUIRE(decode::IsResolvedAddress(locations, 124));
    REQUIRE(decode::IsResolvedAddress(locations, 148));

    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 8));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 24));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 108));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 172));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 400));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations, 500));
    REQUIRE_FALSE(decode::IsResolvedAddress({}, 0));
}

TEST_CASE("ReadResolvedLocationsAnnotation reads the ranges of each buffer", "[resolved_locations]")
{
    const auto locations = decode::ReadResolvedLocationsAnnotation(
        MakeAnnotation({ MakeEntry(7, { MakeRange(16, 1, 0), MakeRange(100, 3, 24) }),
                         MakeEntry(9, { MakeRange(8, 1, 0) }),
                         MakeEntry(7, { MakeRange(32, 1, 0) }) }));

    REQUIRE(locations.size() == 2);
    REQUIRE(locations.at(7).size() == 3);
    REQUIRE(decode::IsResolvedAddress(locations.at(7), 16));
    REQUIRE(decode::IsResolvedAddress(locations.at(7), 148));
    REQUIRE(decode::IsResolvedAddress(locations.at(7), 32));
    REQUIRE(decode::IsResolvedAddress(locations.at(9), 8));
    REQUIRE_FALSE(decode::IsResolvedAddress(locations.at(9), 16));
}

TEST_CASE("ReadResolvedLocationsAnnotation skips invalid input", "[resolved_locations]")
{
    REQUIRE(decode::ReadResolvedLocationsAnnotation("").empty());
    REQUIRE(decode::ReadResolvedLocationsAnnotation("[1, 2]").empty());
    REQUIRE(decode::ReadResolvedLocationsAnnotation("{\"tool\": \"capture\"}").empty());
    REQUIRE(decode::ReadResolvedLocationsAnnotation(MakeAnnotation("AAAA")).empty());

    // "AAAA" is valid base64, but not a full range.
    nlohmann::json entries = nlohmann::json::array();
    entries.push_back(1);
    entries.push_back({ { "buffer", 7 } });
    entries.push_back({ { "buffer", "7" }, { "ranges", "" } });
    entries.push_back({ { "buffer", 7 }, { "ranges", "AAAA" } });
    entries.push_back({ { "buffer", 7 }, { "ranges", "?" } });
    entries.push_back(MakeEntry(9, { MakeRange(8, 1, 0) }));
    const auto locations = decode::ReadResolvedLocationsAnnotation(MakeAnnotation(entries));

    REQUIRE(locations.size() == 1);
    REQUIRE(decode::IsResolvedAddress(locations.at(9), 8));
}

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

#include "decode/vulkan_resolved_locations.h"

#include "util/base64.h"
#include "util/logging.h"
#include "util/platform.h"

#include "nlohmann/json.hpp"

#include <algorithm>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

bool IsResolvedAddress(const ResolvedLocations& locations, uint64_t offset)
{
    return std::ranges::any_of(locations, [offset](const format::ResourceValueRange& range) {
        if (static_cast<format::ResourceValueType>(range.type) != format::ResourceValueType::kBufferDeviceAddress ||
            range.count == 0 || offset < range.offset)
        {
            return false;
        }

        const uint64_t distance = offset - range.offset;
        if (range.count == 1 || range.stride == 0)
        {
            return distance == 0;
        }
        return distance % range.stride == 0 && distance / range.stride < range.count;
    });
}

ResolvedLocationsMap ReadResolvedLocationsAnnotation(const std::string& annotation)
{
    ResolvedLocationsMap result;

    const auto operation = nlohmann::json::parse(annotation, nullptr, false);
    if (!operation.is_object())
    {
        return result;
    }

    const auto entries = operation.find(format::kOperationAnnotationResolvedLocations);
    if (entries == operation.end())
    {
        return result;
    }

    if (!entries->is_array())
    {
        GFXRECON_LOG_WARNING("Ignoring the resolved locations of the operation annotation, which are not a list.");
        return result;
    }

    for (const auto& entry : *entries)
    {
        const auto buffer = entry.is_object() ? entry.find("buffer") : entry.end();
        const auto ranges = entry.is_object() ? entry.find("ranges") : entry.end();

        std::vector<uint8_t> bytes;
        if (buffer == entry.end() || !buffer->is_number_unsigned() || ranges == entry.end() || !ranges->is_string() ||
            !util::Base64Decode(ranges->get_ref<const std::string&>(), bytes) ||
            bytes.size() % sizeof(format::ResourceValueRange) != 0)
        {
            GFXRECON_LOG_WARNING("Ignoring an invalid entry in the resolved locations of the operation annotation.");
            continue;
        }

        ResolvedLocations& locations = result[buffer->get<format::HandleId>()];
        const size_t       old_count = locations.size();
        locations.resize(old_count + bytes.size() / sizeof(format::ResourceValueRange));
        if (!bytes.empty())
        {
            util::platform::MemoryCopy(locations.data() + old_count, bytes.size(), bytes.data(), bytes.size());
        }
    }

    return result;
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

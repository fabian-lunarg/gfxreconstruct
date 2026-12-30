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

#include "decode/fill_memory_2_patch.h"

#include "util/platform.h"

#include <algorithm>
#include <utility>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

// True if the pieces, each [begin, end), cover [begin, end) without a gap.
static bool IsCovered(std::vector<std::pair<uint64_t, uint64_t>>* pieces, uint64_t begin, uint64_t end)
{
    std::sort(pieces->begin(), pieces->end());
    uint64_t covered_end = begin;
    for (const auto& piece : *pieces)
    {
        if (piece.first > covered_end)
        {
            return false;
        }
        covered_end = std::max(covered_end, piece.second);
    }
    return covered_end >= end;
}

FillMemoryPatcher::FillMemoryPatcher(const std::vector<FillMemoryRecord>& records) : records_(records)
{
    size_t total_size = 0;
    for (const FillMemoryRecord& record : records_)
    {
        total_size += static_cast<size_t>(record.size);
        records_end_ = std::max(records_end_, record.offset + record.size);
    }
    storage_.resize(total_size);

    size_t copy_offset = 0;
    for (FillMemoryRecord& record : records_)
    {
        const size_t size = static_cast<size_t>(record.size);
        uint8_t*     copy = storage_.data() + copy_offset;
        util::platform::MemoryCopy(copy, size, record.data, size);
        record.data = copy;
        copy_offset += size;
    }
}

bool FillMemoryPatcher::Patch(const format::ResourceValueRange& range,
                              uint32_t                          value_size,
                              const MapValueFunction&           map_value)
{
    // Overlapping values would be mapped twice.
    if ((range.count > 1) && (range.stride < value_size))
    {
        return false;
    }

    bool     all_patched = true;
    uint64_t offset      = range.offset;
    for (uint32_t i = 0; i < range.count; ++i)
    {
        // No later value can be inside, so a corrupt count does not keep this loop busy.
        if ((records_end_ < value_size) || (offset > records_end_ - value_size))
        {
            return false;
        }
        all_patched = PatchValue(offset, value_size, map_value) && all_patched;
        offset += range.stride;
    }
    return all_patched;
}

bool FillMemoryPatcher::PatchValue(uint64_t offset, uint32_t value_size, const MapValueFunction& map_value)
{
    const uint64_t value_begin = offset;
    const uint64_t value_end   = offset + value_size;

    std::vector<uint8_t>                       value_bytes(value_size, 0);
    std::vector<std::pair<uint64_t, uint64_t>> pieces;

    // Gather in block order, so a later record wins where records overlap, as when they are written.
    for (const FillMemoryRecord& record : records_)
    {
        const uint64_t begin = std::max(value_begin, record.offset);
        const uint64_t end   = std::min(value_end, record.offset + record.size);
        if (begin < end)
        {
            const size_t size = static_cast<size_t>(end - begin);
            util::platform::MemoryCopy(
                value_bytes.data() + (begin - value_begin), size, record.data + (begin - record.offset), size);
            pieces.emplace_back(begin, end);
        }
    }

    if (!IsCovered(&pieces, value_begin, value_end))
    {
        return false;
    }

    map_value(value_bytes.data());

    for (const FillMemoryRecord& record : records_)
    {
        const uint64_t begin = std::max(value_begin, record.offset);
        const uint64_t end   = std::min(value_end, record.offset + record.size);
        if (begin < end)
        {
            // record.data points into storage_, so this is the same copy, but writable.
            uint8_t*     copy = storage_.data() + (record.data - storage_.data());
            const size_t size = static_cast<size_t>(end - begin);
            util::platform::MemoryCopy(
                copy + (begin - record.offset), size, value_bytes.data() + (begin - value_begin), size);
        }
    }
    return true;
}

uint32_t GetVulkanResourceValueSize(format::ResourceValueType type)
{
    switch (type)
    {
        case format::ResourceValueType::kBufferDeviceAddress:
        case format::ResourceValueType::kAccelerationStructureAddress:
            return sizeof(VkDeviceAddress);
        default:
            // kShaderGroupHandle has a device-dependent size, see MapVulkanShaderGroupHandle.
            return 0;
    }
}

void MapVulkanResourceValue(const VulkanDeviceAddressTracker& address_tracker,
                            format::ResourceValueType         type,
                            uint8_t*                          value)
{
    VkDeviceAddress address = 0;
    util::platform::MemoryCopy(&address, sizeof(address), value, sizeof(address));
    if (address == 0)
    {
        return;
    }

    if (type == format::ResourceValueType::kBufferDeviceAddress)
    {
        size_t      offset      = 0;
        const auto* buffer_info = address_tracker.GetBufferByCaptureDeviceAddress(address, &offset);
        if ((buffer_info == nullptr) || (buffer_info->replay_address == 0))
        {
            return;
        }
        address = buffer_info->replay_address + offset;
    }
    else if (type == format::ResourceValueType::kAccelerationStructureAddress)
    {
        const auto& address_map = address_tracker.GetAccelerationStructureDeviceAddressMap();
        const auto  entry       = address_map.find(address);
        if (entry == address_map.end())
        {
            return;
        }
        address = entry->second;
    }

    util::platform::MemoryCopy(value, sizeof(address), &address, sizeof(address));
}

bool MapVulkanShaderGroupHandle(
    const std::unordered_map<graphics::shader_group_handle_t, graphics::shader_group_handle_t>& handle_map,
    uint32_t                                                                                    handle_size,
    uint8_t*                                                                                    value)
{
    const auto entry = handle_map.find(graphics::shader_group_handle_t(value, handle_size));
    if (entry == handle_map.end())
    {
        return false;
    }

    const auto second_entry = handle_map.find(entry->second);
    if ((second_entry != handle_map.end()) && (second_entry->second != entry->second))
    {
        return false;
    }

    util::platform::MemoryCopy(value, handle_size, entry->second.data, handle_size);
    return true;
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

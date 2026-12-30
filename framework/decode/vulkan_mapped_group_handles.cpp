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

#include "decode/vulkan_mapped_group_handles.h"

#include "decode/fill_memory_2_patch.h"

#include <iterator>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

VulkanMappedGroupHandles::Handles::iterator VulkanMappedGroupHandles::FirstAfter(uint64_t offset)
{
    return (offset < kHandleSize) ? handles_.begin() : handles_.upper_bound(offset - kHandleSize);
}

void VulkanMappedGroupHandles::Remove(uint64_t begin, uint64_t end)
{
    auto handle = FirstAfter(begin);
    while ((handle != handles_.end()) && (handle->first < end))
    {
        handle = handles_.erase(handle);
    }
}

bool VulkanMappedGroupHandles::Covers(uint64_t         offset,
                                      uint64_t         size,
                                      uint64_t         stride,
                                      format::HandleId pipeline_id) const
{
    if (size < kHandleSize)
    {
        return false;
    }

    // A stride of 0 means that all indices use the first record.
    const uint64_t step = (stride != 0) ? stride : size;
    for (uint64_t record = 0; record + kHandleSize <= size; record += step)
    {
        const auto handle = handles_.find(offset + record);
        if ((handle == handles_.end()) || (handle->second != pipeline_id))
        {
            return false;
        }
    }
    return true;
}

const uint8_t* VulkanMappedGroupHandles::MapFill(uint64_t              offset,
                                                 uint64_t              size,
                                                 const uint8_t*        data,
                                                 const GetHandleMap&   get_handle_map,
                                                 std::vector<uint8_t>* storage)
{
    const uint8_t* result = data;

    auto handle = FirstAfter(offset);
    while ((handle != handles_.end()) && (handle->first < offset + size))
    {
        bool mapped = false;
        if ((handle->first >= offset) && (handle->first + kHandleSize <= offset + size))
        {
            const HandleMap* handle_map = get_handle_map(handle->second);
            if (handle_map != nullptr)
            {
                if (result == data)
                {
                    storage->assign(data, data + size);
                    result = storage->data();
                }
                mapped =
                    MapVulkanShaderGroupHandle(*handle_map, kHandleSize, storage->data() + (handle->first - offset));
            }
        }
        handle = mapped ? std::next(handle) : handles_.erase(handle);
    }
    return result;
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

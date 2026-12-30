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

#ifndef GFXRECON_DECODE_VULKAN_MAPPED_GROUP_HANDLES_H
#define GFXRECON_DECODE_VULKAN_MAPPED_GROUP_HANDLES_H

#include "format/format.h"
#include "graphics/vulkan_shader_group_handle.h"
#include "util/defines.h"

#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

/// @brief The places in one device memory where a fill wrote shader group handles that are already mapped for replay.
///
/// The address replacer needs no dispatch for a shader binding table that holds only such handles. All offsets are from
/// the start of the memory.
class VulkanMappedGroupHandles
{
  public:
    using HandleMap    = std::unordered_map<graphics::shader_group_handle_t, graphics::shader_group_handle_t>;
    using GetHandleMap = std::function<const HandleMap*(format::HandleId pipeline_id)>;

    static constexpr uint32_t kHandleSize = graphics::shader_group_handle_t::MAX_HANDLE_SIZE;

    /// The handle at offset was mapped with the handle map of the pipeline.
    void Add(uint64_t offset, format::HandleId pipeline_id) { handles_[offset] = pipeline_id; }

    /// Removes the handles that overlap [begin, end).
    void Remove(uint64_t begin, uint64_t end);

    /// True if each record of a shader binding table region starts with a handle mapped for the pipeline.
    bool Covers(uint64_t offset, uint64_t size, uint64_t stride, format::HandleId pipeline_id) const;

    /// @brief Maps the handles at known places in the data of a fill that does not mark them.
    ///
    /// A recorded command buffer can already rely on these places, so a dispatch would come too late. A place that
    /// no longer holds a known handle is removed.
    /// @param storage holds the changed copy of the data, if one is necessary.
    /// @return data or the copy.
    const uint8_t* MapFill(uint64_t              offset,
                           uint64_t              size,
                           const uint8_t*        data,
                           const GetHandleMap&   get_handle_map,
                           std::vector<uint8_t>* storage);

  private:
    using Handles = std::map<uint64_t, format::HandleId>; ///< Offset to pipeline.

    /// First handle that ends after offset.
    Handles::iterator FirstAfter(uint64_t offset);

    Handles handles_;
};

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

#endif // GFXRECON_DECODE_VULKAN_MAPPED_GROUP_HANDLES_H

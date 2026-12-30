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

#include "vulkan_fill_address_modifier.h"

#include "decode/vulkan_pnext_node.h"
#include "format/format_util.h"
#include "graphics/vulkan_struct_get_pnext.h"
#include "util/logging.h"
#include "util/platform.h"

#include <algorithm>
#include <iterator>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)

namespace
{

using References = std::set<util::SpirVParsingUtil::BufferReferenceInfo>;

void Reflect(const uint32_t* code, size_t code_size, References* references)
{
    util::SpirVParsingUtil parser;
    if ((code != nullptr) && parser.ParseBufferReferences(code, code_size))
    {
        const auto found = parser.GetBufferReferenceInfos();
        references->insert(found.begin(), found.end());
    }
}

bool IsBufferDescriptor(VkDescriptorType type)
{
    return (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) || (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) ||
           (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) || (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
}

bool IsDynamic(VkDescriptorType type)
{
    return (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) || (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
}

// Moves binding and element past the end of a binding, as consecutive descriptor updates do.
// Returns false at the end of the layout.
template <typename Layout>
bool NormalizeBinding(const Layout& layout, uint32_t* binding, uint32_t* element)
{
    auto entry = layout.find(*binding);
    while ((entry != layout.end()) && (*element >= entry->second.count))
    {
        *element -= entry->second.count;
        ++entry;
        if (entry != layout.end())
        {
            *binding = entry->first;
        }
    }
    return entry != layout.end();
}

constexpr uint32_t kGroupHandleSize = graphics::shader_group_handle_t::MAX_HANDLE_SIZE;

// Handles in offset order as ranges, with one range for handles of one pipeline that are evenly spaced.
std::vector<format::ResourceValueRange> MakeHandleRanges(const std::map<uint64_t, format::HandleId>& handles)
{
    std::vector<format::ResourceValueRange> ranges;
    for (const auto& [offset, pipeline_id] : handles)
    {
        if (pipeline_id == format::kNullHandleId)
        {
            continue;
        }
        if (!ranges.empty() && (ranges.back().context_id == pipeline_id))
        {
            auto&          range    = ranges.back();
            const uint64_t distance = offset - (range.offset + uint64_t{ range.count - 1 } * range.stride);
            const bool fits = (range.count == 1) ? (distance <= UINT32_MAX) : (distance == uint64_t{ range.stride });
            if (fits && (distance >= kGroupHandleSize))
            {
                range.stride = static_cast<uint32_t>(distance);
                ++range.count;
                continue;
            }
        }
        ranges.push_back(
            { offset, pipeline_id, 1, 0, static_cast<uint32_t>(format::ResourceValueType::kShaderGroupHandle) });
    }
    return ranges;
}

// Writes a whole FillMemoryCommand2 block, not compressed.
void WriteFillMemory2Block(util::MemoryOutputStream*                      stream,
                           format::HandleId                               memory_id,
                           const std::vector<format::ResourceValueRange>& ranges,
                           const std::vector<decode::FillMemoryRecord>&   records)
{
    format::FillMemoryModifierHeader modifier_header{};
    modifier_header.modifier_id = static_cast<uint32_t>(format::FillMemoryModifierId::kResourceValues);
    modifier_header.size        = ranges.size() * sizeof(ranges[0]);

    uint64_t payload_size = sizeof(modifier_header) + modifier_header.size;
    for (const auto& record : records)
    {
        payload_size += sizeof(format::FillMemoryRecordHeader) + record.size;
    }

    format::FillMemoryCommand2Header header{};
    header.meta_header.block_header.type = format::BlockType::kMetaDataBlock;
    header.meta_header.block_header.size = format::GetMetaDataBlockBaseSize(header) + payload_size;
    header.meta_header.meta_data_id =
        format::MakeMetaDataId(format::ApiFamilyId::ApiFamily_Vulkan, format::MetaDataType::kFillMemoryCommand2);
    header.thread_id      = 0; // Consumers do not get the thread of a fill.
    header.memory_id      = memory_id;
    header.layout_version = format::kFillMemoryCommand2LayoutVersion;
    header.modifier_count = 1;
    header.record_count   = static_cast<uint32_t>(records.size());
    header.payload_size   = payload_size;

    stream->Write(&header, sizeof(header));
    stream->Write(&modifier_header, sizeof(modifier_header));
    stream->Write(ranges.data(), static_cast<size_t>(modifier_header.size));
    for (const auto& record : records)
    {
        const format::FillMemoryRecordHeader record_header{ record.offset, record.size };
        stream->Write(&record_header, sizeof(record_header));
        stream->Write(record.data, static_cast<size_t>(record.size));
    }
}

} // namespace

void FillWriterMap::Write(uint64_t begin, uint64_t end, const Writer& writer)
{
    if (begin >= end)
    {
        return;
    }

    // Start at the piece that holds begin, if any.
    auto piece = pieces_.upper_bound(begin);
    if ((piece != pieces_.begin()) && (std::prev(piece)->second.end > begin))
    {
        --piece;
    }

    // Cut out [begin, end), keeping the parts of each piece outside it.
    while ((piece != pieces_.end()) && (piece->first < end))
    {
        const uint64_t piece_begin = piece->first;
        const Piece    old         = piece->second;
        piece                      = pieces_.erase(piece);
        if (piece_begin < begin)
        {
            pieces_[piece_begin] = { begin, old.writer };
        }
        if (old.end > end)
        {
            pieces_[end] = { old.end, old.writer };
        }
    }
    pieces_[begin] = { end, writer };
}

FillWriterMap::Coverage FillWriterMap::Find(uint64_t begin, uint64_t end, Writer* writer) const
{
    auto piece = pieces_.upper_bound(begin);
    if (piece == pieces_.begin())
    {
        return Coverage::kNotWritten;
    }
    --piece;

    const Writer first     = piece->second.writer;
    bool         one_block = true;
    uint64_t     covered   = begin;
    for (; (piece != pieces_.end()) && (covered < end); ++piece)
    {
        if ((piece->first > covered) || (piece->second.end <= covered))
        {
            return Coverage::kNotWritten;
        }
        one_block = one_block && (piece->second.writer == first);
        covered   = piece->second.end;
    }

    if (covered < end)
    {
        return Coverage::kNotWritten;
    }
    if (!one_block)
    {
        return Coverage::kSeveralBlocks;
    }
    *writer = first;
    return Coverage::kOneBlock;
}

bool VulkanFillAddressModifier::CanOptimize()
{
    std::map<format::HandleId, uint64_t> per_memory;
    for (const auto& [location, submits] : locations_)
    {
        ++per_memory[location.first];
    }

    GFXRECON_LOG_INFO("Fill address scan: %" PRIu64 " submitted uses, %zu pointer locations in %zu memories.",
                      submitted_uses_,
                      locations_.size(),
                      per_memory.size());
    for (const auto& [memory_id, count] : per_memory)
    {
        GFXRECON_LOG_INFO("Fill address scan:   memory %" PRIu64 ": %" PRIu64 " locations", memory_id, count);
    }
    for (const auto& [reason, count] : skipped_)
    {
        GFXRECON_LOG_INFO("Fill address scan: skipped %" PRIu64 " pointer fields: %s", count, reason.c_str());
    }
    for (const auto& [call, count] : not_followed_calls_)
    {
        GFXRECON_LOG_INFO("Fill address scan: %" PRIu64 " calls to %s not followed", count, call.c_str());
    }
    for (const auto& [writer, count] : location_reads_)
    {
        GFXRECON_LOG_INFO("Fill address scan: %" PRIu64 " location reads at submit %s", count, writer.c_str());
    }

    size_t value_count = 0;
    for (const auto& [block_index, offsets] : block_values_)
    {
        value_count += offsets.size();
    }
    GFXRECON_LOG_INFO(
        "Fill address scan: %zu values in %zu FillMemoryCommand2 blocks.", value_count, block_values_.size());
    for (const auto& [kind, count] : values_)
    {
        GFXRECON_LOG_INFO("Fill address scan:   %" PRIu64 " values are %s", count, kind.c_str());
    }

    // The write pass marks group handles only. Replay cannot yet tell the address replacer to skip marked addresses.
    size_t handle_count = 0;
    for (const auto& [block_index, handles] : block_handles_)
    {
        handle_count += std::count_if(
            handles.begin(), handles.end(), [](const auto& handle) { return handle.second != format::kNullHandleId; });
    }
    GFXRECON_LOG_INFO(
        "Fill address scan: %zu shader group handles in %zu fill blocks.", handle_count, block_handles_.size());
    for (const auto& [outcome, count] : handle_reads_)
    {
        GFXRECON_LOG_INFO(
            "Fill address scan:   %" PRIu64 " shader group handle reads at submit %s", count, outcome.c_str());
    }

    return handle_count != 0;
}

void VulkanFillAddressModifier::RecordFill(
    format::HandleId memory_id, uint64_t offset, uint64_t size, const uint8_t* data, bool is_fill2)
{
    if (IsModificationPass())
    {
        return;
    }

    // Fill offsets are from the mapped pointer. Locations are from the start of the memory.
    const auto     map_offset = map_offsets_.find(memory_id);
    const uint64_t base       = (map_offset != map_offsets_.end()) ? map_offset->second : 0;
    const uint64_t begin      = base + offset;
    writers_[memory_id].Write(begin, begin + size, { block_index_, is_fill2, base });

    auto& bytes = fill_data_[memory_id];
    if (bytes.size() < begin + size)
    {
        bytes.resize(static_cast<size_t>(begin + size));
    }
    util::platform::MemoryCopy(bytes.data() + begin, static_cast<size_t>(size), data, static_cast<size_t>(size));
}

void VulkanFillAddressModifier::ProcessFillMemoryCommand(uint64_t       memory_id,
                                                         uint64_t       offset,
                                                         uint64_t       size,
                                                         const uint8_t* data)
{
    RecordFill(memory_id, offset, size, data, false);
    MarkHandles(memory_id, {}, { { offset, size, data } });
}

void VulkanFillAddressModifier::ProcessFillMemoryCommand2(uint64_t                                     memory_id,
                                                          const decode::FillMemoryModifiers&           modifiers,
                                                          const std::vector<decode::FillMemoryRecord>& records)
{
    for (const auto& record : records)
    {
        RecordFill(memory_id, record.offset, record.size, record.data, true);
    }
    MarkHandles(memory_id, modifiers, records);
}

void VulkanFillAddressModifier::MarkHandles(format::HandleId                             memory_id,
                                            const decode::FillMemoryModifiers&           modifiers,
                                            const std::vector<decode::FillMemoryRecord>& records)
{
    if (!IsModificationPass())
    {
        return;
    }
    const auto handles = block_handles_.find(block_index_);
    if (handles == block_handles_.end())
    {
        return;
    }

    // Unknown modifiers would get lost, and handles marked twice would be mapped twice.
    const bool has_handles =
        std::any_of(modifiers.resource_values.begin(), modifiers.resource_values.end(), [](const auto& range) {
            return range.type == static_cast<uint32_t>(format::ResourceValueType::kShaderGroupHandle);
        });
    if (has_handles || !modifiers.unknown_ids.empty())
    {
        return;
    }

    auto ranges = MakeHandleRanges(handles->second);
    if (ranges.empty())
    {
        return;
    }
    ranges.insert(ranges.begin(), modifiers.resource_values.begin(), modifiers.resource_values.end());

    util::MemoryOutputStream block;
    WriteFillMemory2Block(&block, memory_id, ranges, records);
    CurrentBlockEdit().DropBlock();
    CurrentBlockEdit().AddMetaCommand(BlockEdit::Position::kBefore, block);
}

void VulkanFillAddressModifier::Process_vkFreeMemory(const decode::ApiCallInfo& call_info,
                                                     decode::args::FreeMemory&  args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        writers_.erase(args.memory);
        fill_data_.erase(args.memory);
        map_offsets_.erase(args.memory);
    }
}

template <typename Args>
void VulkanFillAddressModifier::RecordDeviceAddress(Args& args)
{
    if (IsModificationPass() || (args.result == 0) || args.pInfo.IsNull())
    {
        return;
    }
    const auto buffer = buffers_.find(args.pInfo.GetMetaStructPointer()->buffer);
    if (buffer != buffers_.end())
    {
        auto& end = capture_addresses_[args.result];
        end       = std::max(end, args.result + buffer->second.size);

        address_buffers_[args.result] = buffer->first;
    }
}

void VulkanFillAddressModifier::Process_vkGetBufferDeviceAddress(const decode::ApiCallInfo&            call_info,
                                                                 decode::args::GetBufferDeviceAddress& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordDeviceAddress(args);
}

void VulkanFillAddressModifier::Process_vkGetBufferDeviceAddressKHR(const decode::ApiCallInfo&               call_info,
                                                                    decode::args::GetBufferDeviceAddressKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordDeviceAddress(args);
}

void VulkanFillAddressModifier::Process_vkGetBufferDeviceAddressEXT(const decode::ApiCallInfo&               call_info,
                                                                    decode::args::GetBufferDeviceAddressEXT& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordDeviceAddress(args);
}

void VulkanFillAddressModifier::Process_vkCreateBuffer(const decode::ApiCallInfo&  call_info,
                                                       decode::args::CreateBuffer& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pBuffer.IsNull() || args.pCreateInfo.IsNull())
    {
        return;
    }
    buffers_[*args.pBuffer.GetPointer()].size = args.pCreateInfo.GetPointer()->size;
}

void VulkanFillAddressModifier::Process_vkDestroyBuffer(const decode::ApiCallInfo&   call_info,
                                                        decode::args::DestroyBuffer& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        std::erase_if(address_buffers_, [&args](const auto& entry) { return entry.second == args.buffer; });
    }
}

void VulkanFillAddressModifier::Process_vkBindBufferMemory(const decode::ApiCallInfo&      call_info,
                                                           decode::args::BindBufferMemory& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass())
    {
        return;
    }
    auto& buffer         = buffers_[args.buffer];
    buffer.memory_id     = args.memory;
    buffer.memory_offset = args.memoryOffset;
}

template <typename Args>
void VulkanFillAddressModifier::RecordBufferBinds2(Args& args)
{
    if (IsModificationPass() || args.pBindInfos.IsNull())
    {
        return;
    }
    const auto* bind_infos = args.pBindInfos.GetMetaStructPointer();
    for (uint32_t i = 0; i < args.bindInfoCount; ++i)
    {
        auto& buffer         = buffers_[bind_infos[i].buffer];
        buffer.memory_id     = bind_infos[i].memory;
        buffer.memory_offset = bind_infos[i].decoded_value->memoryOffset;
    }
}

void VulkanFillAddressModifier::Process_vkBindBufferMemory2(const decode::ApiCallInfo&       call_info,
                                                            decode::args::BindBufferMemory2& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordBufferBinds2(args);
}

void VulkanFillAddressModifier::Process_vkBindBufferMemory2KHR(const decode::ApiCallInfo&          call_info,
                                                               decode::args::BindBufferMemory2KHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordBufferBinds2(args);
}

void VulkanFillAddressModifier::RecordMap(format::HandleId memory_id, uint64_t offset)
{
    if (!IsModificationPass())
    {
        map_offsets_[memory_id] = offset;
    }
}

void VulkanFillAddressModifier::Process_vkMapMemory(const decode::ApiCallInfo& call_info, decode::args::MapMemory& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordMap(args.memory, args.offset);
}

void VulkanFillAddressModifier::Process_vkMapMemory2(const decode::ApiCallInfo& call_info,
                                                     decode::args::MapMemory2&  args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!args.pMemoryMapInfo.IsNull())
    {
        RecordMap(args.pMemoryMapInfo.GetMetaStructPointer()->memory, args.pMemoryMapInfo.GetPointer()->offset);
    }
}

void VulkanFillAddressModifier::Process_vkMapMemory2KHR(const decode::ApiCallInfo&   call_info,
                                                        decode::args::MapMemory2KHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!args.pMemoryMapInfo.IsNull())
    {
        RecordMap(args.pMemoryMapInfo.GetMetaStructPointer()->memory, args.pMemoryMapInfo.GetPointer()->offset);
    }
}

void VulkanFillAddressModifier::Process_vkCreateShaderModule(const decode::ApiCallInfo&        call_info,
                                                             decode::args::CreateShaderModule& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pShaderModule.IsNull() || args.pCreateInfo.IsNull())
    {
        return;
    }
    const auto* create_info = args.pCreateInfo.GetPointer();
    Reflect(create_info->pCode, create_info->codeSize, &module_references_[*args.pShaderModule.GetPointer()]);
}

void VulkanFillAddressModifier::AddStageReferences(format::HandleId                                       pipeline_id,
                                                   const decode::Decoded_VkPipelineShaderStageCreateInfo& stage_meta,
                                                   const VkPipelineShaderStageCreateInfo&                 stage)
{
    auto& references = pipeline_references_[pipeline_id];
    if (stage_meta.module != format::kNullHandleId)
    {
        const auto entry = module_references_.find(stage_meta.module);
        if (entry != module_references_.end())
        {
            references.insert(entry->second.begin(), entry->second.end());
        }
    }
    else if (const auto* module = graphics::vulkan_struct_get_pnext<VkShaderModuleCreateInfo>(&stage))
    {
        // SPIR-V inlined in the stage (VK_KHR_maintenance5).
        Reflect(module->pCode, module->codeSize, &references);
    }
}

void VulkanFillAddressModifier::AddLibraryReferences(format::HandleId                                      pipeline_id,
                                                     const decode::Decoded_VkPipelineLibraryCreateInfoKHR* library)
{
    if ((library == nullptr) || library->pLibraries.IsNull())
    {
        return;
    }
    auto&       references  = pipeline_references_[pipeline_id];
    const auto* library_ids = library->pLibraries.GetPointer();
    pipeline_libraries_[pipeline_id].assign(library_ids, library_ids + library->pLibraries.GetLength());
    for (size_t i = 0; i < library->pLibraries.GetLength(); ++i)
    {
        const auto entry = pipeline_references_.find(library_ids[i]);
        if (entry != pipeline_references_.end())
        {
            references.insert(entry->second.begin(), entry->second.end());
        }
    }
}

template <typename Args>
void VulkanFillAddressModifier::RecordPipelines(Args& args)
{
    if (IsModificationPass() || args.pPipelines.IsNull() || args.pCreateInfos.IsNull())
    {
        return;
    }
    const auto* pipeline_ids = args.pPipelines.GetPointer();
    const auto* infos_meta   = args.pCreateInfos.GetMetaStructPointer();
    const auto* infos        = args.pCreateInfos.GetPointer();

    for (size_t i = 0; i < args.pPipelines.GetLength(); ++i)
    {
        const auto& info_meta = infos_meta[i];
        if constexpr (std::is_same_v<Args, decode::args::CreateComputePipelines>)
        {
            AddStageReferences(pipeline_ids[i], *info_meta.stage, infos[i].stage);
        }
        else
        {
            if (info_meta.pStages != nullptr && !info_meta.pStages->IsNull())
            {
                const auto* stages_meta = info_meta.pStages->GetMetaStructPointer();
                for (size_t s = 0; s < info_meta.pStages->GetLength(); ++s)
                {
                    AddStageReferences(pipeline_ids[i], stages_meta[s], infos[i].pStages[s]);
                }
            }

            if constexpr (std::is_same_v<Args, decode::args::CreateRayTracingPipelinesKHR>)
            {
                if (info_meta.pLibraryInfo != nullptr && !info_meta.pLibraryInfo->IsNull())
                {
                    AddLibraryReferences(pipeline_ids[i], info_meta.pLibraryInfo->GetMetaStructPointer());
                }
            }
            else
            {
                AddLibraryReferences(
                    pipeline_ids[i],
                    decode::GetPNextMetaStruct<decode::Decoded_VkPipelineLibraryCreateInfoKHR>(info_meta.pNext));
            }
        }
    }
}

void VulkanFillAddressModifier::Process_vkCreateGraphicsPipelines(const decode::ApiCallInfo&             call_info,
                                                                  decode::args::CreateGraphicsPipelines& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordPipelines(args);
}

void VulkanFillAddressModifier::Process_vkCreateComputePipelines(const decode::ApiCallInfo&            call_info,
                                                                 decode::args::CreateComputePipelines& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordPipelines(args);
}

void VulkanFillAddressModifier::Process_vkCreateRayTracingPipelinesKHR(const decode::ApiCallInfo& call_info,
                                                                       decode::args::CreateRayTracingPipelinesKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordPipelines(args);
}

void VulkanFillAddressModifier::Process_vkGetRayTracingShaderGroupHandlesKHR(
    const decode::ApiCallInfo& call_info, decode::args::GetRayTracingShaderGroupHandlesKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pData.IsNull())
    {
        return;
    }
    // The spec sets shaderGroupHandleSize to exactly 32.
    const size_t   count = std::min<size_t>(args.groupCount, args.pData.GetLength() / kGroupHandleSize);
    const uint8_t* data  = args.pData.GetPointer();
    for (size_t i = 0; i < count; ++i)
    {
        pipeline_handles_[args.pipeline].insert({ data + i * kGroupHandleSize, kGroupHandleSize });
    }
}

void VulkanFillAddressModifier::Process_vkCreateDescriptorSetLayout(const decode::ApiCallInfo&               call_info,
                                                                    decode::args::CreateDescriptorSetLayout& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pSetLayout.IsNull() || args.pCreateInfo.IsNull())
    {
        return;
    }
    const auto* create_info = args.pCreateInfo.GetPointer();
    auto&       layout      = set_layouts_[*args.pSetLayout.GetPointer()];
    for (uint32_t i = 0; i < create_info->bindingCount; ++i)
    {
        const auto& binding     = create_info->pBindings[i];
        layout[binding.binding] = { binding.descriptorType, binding.descriptorCount };
    }
}

void VulkanFillAddressModifier::Process_vkAllocateDescriptorSets(const decode::ApiCallInfo&            call_info,
                                                                 decode::args::AllocateDescriptorSets& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pDescriptorSets.IsNull() || args.pAllocateInfo.IsNull())
    {
        return;
    }
    const auto* allocate_info = args.pAllocateInfo.GetMetaStructPointer();
    const auto* layout_ids    = allocate_info->pSetLayouts.GetPointer();
    const auto* set_ids       = args.pDescriptorSets.GetPointer();

    for (size_t i = 0; i < args.pDescriptorSets.GetLength(); ++i)
    {
        const auto layout = set_layouts_.find(layout_ids[i]);
        sets_[set_ids[i]] = { allocate_info->descriptorPool,
                              (layout != set_layouts_.end()) ? &layout->second : nullptr,
                              {} };
    }
}

void VulkanFillAddressModifier::Process_vkFreeDescriptorSets(const decode::ApiCallInfo&        call_info,
                                                             decode::args::FreeDescriptorSets& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pDescriptorSets.IsNull())
    {
        return;
    }
    const auto* set_ids = args.pDescriptorSets.GetPointer();
    for (size_t i = 0; i < args.pDescriptorSets.GetLength(); ++i)
    {
        sets_.erase(set_ids[i]);
    }
}

void VulkanFillAddressModifier::Process_vkResetDescriptorPool(const decode::ApiCallInfo&         call_info,
                                                              decode::args::ResetDescriptorPool& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        std::erase_if(sets_, [&args](const auto& entry) { return entry.second.pool_id == args.descriptorPool; });
    }
}

void VulkanFillAddressModifier::Process_vkDestroyDescriptorPool(const decode::ApiCallInfo&           call_info,
                                                                decode::args::DestroyDescriptorPool& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        std::erase_if(sets_, [&args](const auto& entry) { return entry.second.pool_id == args.descriptorPool; });
    }
}

void VulkanFillAddressModifier::WriteBuffers(format::HandleId                              set_id,
                                             uint32_t                                      binding,
                                             uint32_t                                      array_element,
                                             uint32_t                                      count,
                                             const decode::Decoded_VkDescriptorBufferInfo* buffer_infos)
{
    const auto set = sets_.find(set_id);
    if ((set == sets_.end()) || (set->second.layout == nullptr) || (buffer_infos == nullptr))
    {
        ++skipped_["descriptor write to an unknown set or layout"];
        return;
    }
    const SetLayout& layout = *set->second.layout;

    for (uint32_t i = 0; i < count; ++i, ++array_element)
    {
        if (!NormalizeBinding(layout, &binding, &array_element))
        {
            break;
        }
        auto& descriptors = set->second.bindings[binding];
        descriptors.resize(layout.at(binding).count);
        descriptors[array_element] = { buffer_infos[i].buffer,
                                       buffer_infos[i].decoded_value->offset,
                                       buffer_infos[i].decoded_value->range };
    }
}

void VulkanFillAddressModifier::Process_vkUpdateDescriptorSets(const decode::ApiCallInfo&          call_info,
                                                               decode::args::UpdateDescriptorSets& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass())
    {
        return;
    }

    if (!args.pDescriptorWrites.IsNull())
    {
        const auto* writes      = args.pDescriptorWrites.GetPointer();
        const auto* writes_meta = args.pDescriptorWrites.GetMetaStructPointer();
        for (uint32_t i = 0; i < args.descriptorWriteCount; ++i)
        {
            if (IsBufferDescriptor(writes[i].descriptorType) && (writes_meta[i].pBufferInfo != nullptr) &&
                !writes_meta[i].pBufferInfo->IsNull())
            {
                WriteBuffers(writes_meta[i].dstSet,
                             writes[i].dstBinding,
                             writes[i].dstArrayElement,
                             writes[i].descriptorCount,
                             writes_meta[i].pBufferInfo->GetMetaStructPointer());
            }
        }
    }

    if (!args.pDescriptorCopies.IsNull())
    {
        const auto* copies      = args.pDescriptorCopies.GetPointer();
        const auto* copies_meta = args.pDescriptorCopies.GetMetaStructPointer();
        for (uint32_t i = 0; i < args.descriptorCopyCount; ++i)
        {
            const auto src = sets_.find(copies_meta[i].srcSet);
            const auto dst = sets_.find(copies_meta[i].dstSet);
            if ((src == sets_.end()) || (dst == sets_.end()) || (src->second.layout == nullptr) ||
                (dst->second.layout == nullptr))
            {
                ++skipped_["descriptor copy with an unknown set or layout"];
                continue;
            }

            uint32_t src_binding = copies[i].srcBinding;
            uint32_t src_element = copies[i].srcArrayElement;
            uint32_t dst_binding = copies[i].dstBinding;
            uint32_t dst_element = copies[i].dstArrayElement;
            for (uint32_t c = 0; c < copies[i].descriptorCount; ++c, ++src_element, ++dst_element)
            {
                if (!NormalizeBinding(*src->second.layout, &src_binding, &src_element) ||
                    !NormalizeBinding(*dst->second.layout, &dst_binding, &dst_element))
                {
                    break;
                }

                // A copy of a descriptor this pass does not track clears the destination.
                BufferDescriptor descriptor;
                const auto       src_descriptors = src->second.bindings.find(src_binding);
                if ((src_descriptors != src->second.bindings.end()) && (src_element < src_descriptors->second.size()))
                {
                    descriptor = src_descriptors->second[src_element];
                }

                auto& dst_descriptors = dst->second.bindings[dst_binding];
                dst_descriptors.resize(dst->second.layout->at(dst_binding).count);
                dst_descriptors[dst_element] = descriptor;
            }
        }
    }
}

template <typename Args>
void VulkanFillAddressModifier::RecordTemplate(Args& args)
{
    if (IsModificationPass() || args.pDescriptorUpdateTemplate.IsNull() || args.pCreateInfo.IsNull())
    {
        return;
    }

    // The capture packs the buffer infos of all buffer entries together, in entry order.
    const auto* create_info = args.pCreateInfo.GetPointer();
    auto&       entries     = templates_[*args.pDescriptorUpdateTemplate.GetPointer()];
    for (uint32_t i = 0; i < create_info->descriptorUpdateEntryCount; ++i)
    {
        const auto& entry = create_info->pDescriptorUpdateEntries[i];
        if (IsBufferDescriptor(entry.descriptorType))
        {
            entries.push_back({ entry.dstBinding, entry.dstArrayElement, entry.descriptorCount });
        }
    }
}

void VulkanFillAddressModifier::Process_vkCreateDescriptorUpdateTemplate(
    const decode::ApiCallInfo& call_info, decode::args::CreateDescriptorUpdateTemplate& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTemplate(args);
}

void VulkanFillAddressModifier::Process_vkCreateDescriptorUpdateTemplateKHR(
    const decode::ApiCallInfo& call_info, decode::args::CreateDescriptorUpdateTemplateKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTemplate(args);
}

template <typename Args>
void VulkanFillAddressModifier::RecordTemplateUpdate(Args& args)
{
    if (IsModificationPass())
    {
        return;
    }
    const auto entries = templates_.find(args.descriptorUpdateTemplate);
    if (entries == templates_.end())
    {
        ++skipped_["descriptor template update with an unknown template"];
        return;
    }

    const auto*  buffer_infos = args.pData.GetBufferInfoMetaStructPointer();
    const size_t buffer_count = args.pData.GetBufferInfoCount();
    size_t       first        = 0;
    for (const auto& entry : entries->second)
    {
        if (first + entry.count > buffer_count)
        {
            ++skipped_["descriptor template data shorter than its entries"];
            break;
        }
        WriteBuffers(args.descriptorSet, entry.binding, entry.array_element, entry.count, buffer_infos + first);
        first += entry.count;
    }
}

void VulkanFillAddressModifier::Process_vkUpdateDescriptorSetWithTemplate(
    const decode::ApiCallInfo& call_info, decode::args::UpdateDescriptorSetWithTemplate& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTemplateUpdate(args);
}

void VulkanFillAddressModifier::Process_vkUpdateDescriptorSetWithTemplateKHR(
    const decode::ApiCallInfo& call_info, decode::args::UpdateDescriptorSetWithTemplateKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTemplateUpdate(args);
}

void VulkanFillAddressModifier::Process_vkBeginCommandBuffer(const decode::ApiCallInfo&        call_info,
                                                             decode::args::BeginCommandBuffer& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        command_buffers_[args.commandBuffer] = {};
    }
}

void VulkanFillAddressModifier::Process_vkFreeCommandBuffers(const decode::ApiCallInfo&        call_info,
                                                             decode::args::FreeCommandBuffers& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pCommandBuffers.IsNull())
    {
        return;
    }
    const auto* ids = args.pCommandBuffers.GetPointer();
    for (size_t i = 0; i < args.pCommandBuffers.GetLength(); ++i)
    {
        command_buffers_.erase(ids[i]);
    }
}

void VulkanFillAddressModifier::Process_vkCmdBindPipeline(const decode::ApiCallInfo&     call_info,
                                                          decode::args::CmdBindPipeline& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (!IsModificationPass())
    {
        command_buffers_[args.commandBuffer].bound[args.pipelineBindPoint].pipeline_id = args.pipeline;
    }
}

void VulkanFillAddressModifier::Process_vkCmdBindDescriptorSets(const decode::ApiCallInfo&           call_info,
                                                                decode::args::CmdBindDescriptorSets& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pDescriptorSets.IsNull())
    {
        return;
    }

    auto&           bound           = command_buffers_[args.commandBuffer].bound[args.pipelineBindPoint];
    const auto*     set_ids         = args.pDescriptorSets.GetPointer();
    const uint32_t* dynamic_offsets = args.pDynamicOffsets.IsNull() ? nullptr : args.pDynamicOffsets.GetPointer();
    uint32_t        next_dynamic    = 0;

    for (uint32_t i = 0; i < args.descriptorSetCount; ++i)
    {
        BoundSet bound_set{ set_ids[i], {} };

        // Dynamic offsets go to the dynamic descriptors of each set in binding order.
        const auto set = sets_.find(set_ids[i]);
        if ((set != sets_.end()) && (set->second.layout != nullptr))
        {
            for (const auto& [binding, layout_binding] : *set->second.layout)
            {
                for (uint32_t e = 0; IsDynamic(layout_binding.type) && (e < layout_binding.count); ++e)
                {
                    const bool has_offset = (dynamic_offsets != nullptr) && (next_dynamic < args.dynamicOffsetCount);
                    bound_set.dynamic_offsets.push_back(has_offset ? dynamic_offsets[next_dynamic] : 0);
                    ++next_dynamic;
                }
            }
        }
        bound.sets[args.firstSet + i] = std::move(bound_set);
    }
}

void VulkanFillAddressModifier::Process_vkCmdExecuteCommands(const decode::ApiCallInfo&        call_info,
                                                             decode::args::CmdExecuteCommands& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pCommandBuffers.IsNull())
    {
        return;
    }
    auto&       secondaries = command_buffers_[args.commandBuffer].secondaries;
    const auto* ids         = args.pCommandBuffers.GetPointer();
    secondaries.insert(secondaries.end(), ids, ids + args.pCommandBuffers.GetLength());
}

void VulkanFillAddressModifier::RecordUse(format::HandleId command_buffer_id, VkPipelineBindPoint bind_point)
{
    if (IsModificationPass())
    {
        return;
    }
    auto&      command_buffer = command_buffers_[command_buffer_id];
    const auto bound          = command_buffer.bound.find(bind_point);
    if ((bound == command_buffer.bound.end()) || !pipeline_references_.contains(bound->second.pipeline_id))
    {
        return;
    }

    // Descriptor contents are read at submit, so keep the bound sets, not the buffers.
    if (command_buffer.uses.empty() || !(command_buffer.uses.back() == bound->second))
    {
        command_buffer.uses.push_back(bound->second);
    }
}

template <typename Args>
void VulkanFillAddressModifier::RecordTrace(Args& args)
{
    RecordUse(args.commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
    if (IsModificationPass())
    {
        return;
    }

    auto& command_buffer = command_buffers_[args.commandBuffer];
    Trace trace;
    trace.pipeline_id = command_buffer.bound[VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR].pipeline_id;

    for (const auto* region_decoder : { &args.pRaygenShaderBindingTable,
                                        &args.pMissShaderBindingTable,
                                        &args.pHitShaderBindingTable,
                                        &args.pCallableShaderBindingTable })
    {
        const auto* region = region_decoder->GetPointer();
        if ((region == nullptr) || (region->deviceAddress == 0) || (region->size == 0))
        {
            continue;
        }

        const auto next = address_buffers_.upper_bound(region->deviceAddress);
        if (next != address_buffers_.begin())
        {
            const auto&    entry         = *std::prev(next);
            const auto&    buffer        = buffers_[entry.second];
            const uint64_t buffer_offset = region->deviceAddress - entry.first;
            if ((buffer.memory_id != format::kNullHandleId) && (buffer_offset < buffer.size) &&
                (region->size <= buffer.size - buffer_offset))
            {
                trace.regions.push_back(
                    { { buffer.memory_id, buffer.memory_offset + buffer_offset }, region->size, region->stride });
                continue;
            }
        }
        ++handle_reads_["skipped, table region not in a known buffer"];
    }

    if (command_buffer.traces.empty() || !(command_buffer.traces.back() == trace))
    {
        command_buffer.traces.push_back(std::move(trace));
    }
}

void VulkanFillAddressModifier::Process_vkCmdTraceRaysKHR(const decode::ApiCallInfo&     call_info,
                                                          decode::args::CmdTraceRaysKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTrace(args);
}

void VulkanFillAddressModifier::Process_vkCmdTraceRaysIndirectKHR(const decode::ApiCallInfo&             call_info,
                                                                  decode::args::CmdTraceRaysIndirectKHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordTrace(args);
}

void VulkanFillAddressModifier::Process_vkCmdTraceRaysIndirect2KHR(const decode::ApiCallInfo&              call_info,
                                                                   decode::args::CmdTraceRaysIndirect2KHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordUse(args.commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
    ++handle_reads_["skipped, table regions in an indirect buffer"];
}

void VulkanFillAddressModifier::ResolveTrace(const Trace& trace)
{
    for (const auto& region : trace.regions)
    {
        // A stride of 0 means that all indices use the first record.
        const uint64_t stride = (region.stride != 0) ? region.stride : region.size;
        for (uint64_t offset = 0; offset + kGroupHandleSize <= region.size; offset += stride)
        {
            AssignHandleWriter(trace.pipeline_id, { region.location.first, region.location.second + offset });
        }
    }
}

void VulkanFillAddressModifier::AssignHandleWriter(format::HandleId pipeline_id, const Location& location)
{
    FillWriterMap::Writer   writer;
    FillWriterMap::Coverage coverage = FillWriterMap::Coverage::kNotWritten;
    const auto              writers  = writers_.find(location.first);
    if (writers != writers_.end())
    {
        coverage = writers->second.Find(location.second, location.second + kGroupHandleSize, &writer);
    }
    if (coverage != FillWriterMap::Coverage::kOneBlock)
    {
        ++handle_reads_[(coverage == FillWriterMap::Coverage::kNotWritten) ? "skipped, not written by a fill"
                                                                           : "skipped, written by more than one block"];
        return;
    }

    const graphics::shader_group_handle_t handle(fill_data_.at(location.first).data() + location.second,
                                                 kGroupHandleSize);
    if (handle == graphics::shader_group_handle_t{})
    {
        ++handle_reads_["skipped, null"];
        return;
    }
    const format::HandleId owner_id = FindHandleOwner(pipeline_id, handle, 0);
    if (owner_id == format::kNullHandleId)
    {
        ++handle_reads_["skipped, not a handle of the bound pipeline"];
        return;
    }

    auto& handles              = block_handles_[writer.block_index];
    const auto [entry, is_new] = handles.try_emplace(location.second - writer.map_offset, owner_id);
    if (!is_new && (entry->second != owner_id))
    {
        // The pipelines can have different replay handles, so leave this one to the address replacer.
        entry->second = format::kNullHandleId;
        ++handle_reads_["skipped, read with different pipelines"];
        return;
    }
    ++handle_reads_["given to a fill block"];
}

format::HandleId VulkanFillAddressModifier::FindHandleOwner(format::HandleId                       pipeline_id,
                                                            const graphics::shader_group_handle_t& handle,
                                                            uint32_t                               depth) const
{
    const auto handles = pipeline_handles_.find(pipeline_id);
    if ((handles != pipeline_handles_.end()) && handles->second.contains(handle))
    {
        return pipeline_id;
    }

    // The app can also get the handles from a pipeline library. Libraries can hold libraries.
    constexpr uint32_t kMaxDepth = 8;
    const auto         libraries = pipeline_libraries_.find(pipeline_id);
    if ((libraries != pipeline_libraries_.end()) && (depth < kMaxDepth))
    {
        for (const auto library_id : libraries->second)
        {
            const format::HandleId owner_id = FindHandleOwner(library_id, handle, depth + 1);
            if (owner_id != format::kNullHandleId)
            {
                return owner_id;
            }
        }
    }
    return format::kNullHandleId;
}

void VulkanFillAddressModifier::ResolveUse(const Use& use)
{
    ++submitted_uses_;

    const auto references = pipeline_references_.find(use.pipeline_id);
    if (references == pipeline_references_.end())
    {
        return;
    }

    for (const auto& reference : references->second)
    {
        using Source = util::SpirVParsingUtil::BufferReferenceLocation;
        if ((reference.source != Source::UNIFORM_BUFFER) && (reference.source != Source::STORAGE_BUFFER))
        {
            ++skipped_["not in a buffer descriptor"];
            continue;
        }
        if (reference.chain)
        {
            ++skipped_["chain"];
            continue;
        }
        if (reference.array_stride != 0)
        {
            ++skipped_["pointer array"];
            continue;
        }

        const auto bound_set = use.sets.find(reference.set);
        if (bound_set == use.sets.end())
        {
            ++skipped_["set not bound"];
            continue;
        }
        const auto set = sets_.find(bound_set->second.set_id);
        if ((set == sets_.end()) || (set->second.layout == nullptr))
        {
            ++skipped_["unknown set"];
            continue;
        }
        const auto descriptors = set->second.bindings.find(reference.binding);
        if (descriptors == set->second.bindings.end())
        {
            ++skipped_["binding holds no buffer descriptor"];
            continue;
        }

        // Index of this binding's first dynamic offset in the set.
        uint32_t dynamic_index = 0;
        for (const auto& [binding, layout_binding] : *set->second.layout)
        {
            if (binding >= reference.binding)
            {
                break;
            }
            dynamic_index += IsDynamic(layout_binding.type) ? layout_binding.count : 0;
        }
        const bool dynamic = IsDynamic(set->second.layout->at(reference.binding).type);

        for (size_t element = 0; element < descriptors->second.size(); ++element)
        {
            const auto& descriptor = descriptors->second[element];
            if (descriptor.buffer_id == format::kNullHandleId)
            {
                continue;
            }
            const auto buffer = buffers_.find(descriptor.buffer_id);
            if ((buffer == buffers_.end()) || (buffer->second.memory_id == format::kNullHandleId))
            {
                ++skipped_["buffer not bound to memory"];
                continue;
            }

            uint64_t dynamic_offset = 0;
            if (dynamic)
            {
                const size_t index   = dynamic_index + element;
                const auto&  offsets = bound_set->second.dynamic_offsets;
                dynamic_offset       = (index < offsets.size()) ? offsets[index] : 0;
            }

            const uint64_t range =
                (descriptor.range == VK_WHOLE_SIZE) ? (buffer->second.size - descriptor.offset) : descriptor.range;
            if (reference.buffer_offset + sizeof(VkDeviceAddress) > range)
            {
                ++skipped_["outside the descriptor range"];
                continue;
            }

            const uint64_t offset =
                buffer->second.memory_offset + descriptor.offset + dynamic_offset + reference.buffer_offset;
            AssignWriter({ buffer->second.memory_id, offset });
        }
    }
}

void VulkanFillAddressModifier::AssignWriter(const Location& location)
{
    ++locations_[location];

    // The GPU reads the location at submit, so the last fill before the submit wrote the value.
    FillWriterMap::Writer   writer;
    FillWriterMap::Coverage coverage = FillWriterMap::Coverage::kNotWritten;
    const auto              writers  = writers_.find(location.first);
    if (writers != writers_.end())
    {
        coverage = writers->second.Find(location.second, location.second + sizeof(VkDeviceAddress), &writer);
    }

    if (coverage == FillWriterMap::Coverage::kNotWritten)
    {
        ++location_reads_["not written by a fill"];
        return;
    }
    if (coverage == FillWriterMap::Coverage::kSeveralBlocks)
    {
        ++location_reads_["written by more than one block"];
        return;
    }
    if (!writer.is_fill2)
    {
        ++location_reads_["written by a FillMemoryCommand"];
        return;
    }

    ++location_reads_["written by one FillMemoryCommand2 block"];
    if (block_values_[writer.block_index].insert(location.second - writer.map_offset).second)
    {
        CountValue(location);
    }
}

void VulkanFillAddressModifier::CountValue(const Location& location)
{
    VkDeviceAddress value = 0;
    util::platform::MemoryCopy(
        &value, sizeof(value), fill_data_.at(location.first).data() + location.second, sizeof(value));

    if (value == 0)
    {
        ++values_["null"];
        return;
    }
    auto range = capture_addresses_.upper_bound(value);
    if ((range != capture_addresses_.begin()) && (value < std::prev(range)->second))
    {
        ++values_["capture buffer addresses"];
    }
    else
    {
        ++values_["neither null nor a capture buffer address"];
    }
}

void VulkanFillAddressModifier::ResolveCommandBuffer(format::HandleId command_buffer_id, uint32_t depth)
{
    // Secondaries nest one level, or a few with VK_EXT_nested_command_buffer.
    constexpr uint32_t kMaxDepth = 8;
    const auto         entry     = command_buffers_.find(command_buffer_id);
    if ((entry == command_buffers_.end()) || (depth > kMaxDepth))
    {
        return;
    }
    for (const auto& use : entry->second.uses)
    {
        ResolveUse(use);
    }
    for (const auto& trace : entry->second.traces)
    {
        ResolveTrace(trace);
    }
    for (const auto secondary_id : entry->second.secondaries)
    {
        ResolveCommandBuffer(secondary_id, depth + 1);
    }
}

void VulkanFillAddressModifier::Process_vkQueueSubmit(const decode::ApiCallInfo& call_info,
                                                      decode::args::QueueSubmit& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    if (IsModificationPass() || args.pSubmits.IsNull())
    {
        return;
    }
    const auto* submits = args.pSubmits.GetMetaStructPointer();
    for (uint32_t i = 0; i < args.submitCount; ++i)
    {
        const auto* ids = submits[i].pCommandBuffers.GetPointer();
        for (size_t c = 0; c < submits[i].pCommandBuffers.GetLength(); ++c)
        {
            ResolveCommandBuffer(ids[c], 0);
        }
    }
}

template <typename Args>
void VulkanFillAddressModifier::RecordSubmit2(Args& args)
{
    if (IsModificationPass() || args.pSubmits.IsNull())
    {
        return;
    }
    const auto* submits = args.pSubmits.GetMetaStructPointer();
    for (uint32_t i = 0; i < args.submitCount; ++i)
    {
        if ((submits[i].pCommandBufferInfos == nullptr) || submits[i].pCommandBufferInfos->IsNull())
        {
            continue;
        }
        const auto* infos = submits[i].pCommandBufferInfos->GetMetaStructPointer();
        for (size_t c = 0; c < submits[i].pCommandBufferInfos->GetLength(); ++c)
        {
            ResolveCommandBuffer(infos[c].commandBuffer, 0);
        }
    }
}

void VulkanFillAddressModifier::Process_vkQueueSubmit2(const decode::ApiCallInfo&  call_info,
                                                       decode::args::QueueSubmit2& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordSubmit2(args);
}

void VulkanFillAddressModifier::Process_vkQueueSubmit2KHR(const decode::ApiCallInfo&     call_info,
                                                          decode::args::QueueSubmit2KHR& args)
{
    GFXRECON_UNREFERENCED_PARAMETER(call_info);
    RecordSubmit2(args);
}

GFXRECON_END_NAMESPACE(gfxrecon)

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

#ifndef GFXRECON_DECODE_VULKAN_RESOLVED_LOCATIONS_H
#define GFXRECON_DECODE_VULKAN_RESOLVED_LOCATIONS_H

#include "format/format.h"
#include "util/defines.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

/// Locations in one buffer that hold replay-time values when a command reads them. Offsets are from the buffer start.
using ResolvedLocations = std::vector<format::ResourceValueRange>;

/// Resolved locations by capture buffer id.
using ResolvedLocationsMap = std::unordered_map<format::HandleId, ResolvedLocations>;

/// @brief Checks if a buffer device address at offset is one of the locations.
bool IsResolvedAddress(const ResolvedLocations& locations, uint64_t offset);

/// @brief Reads format::kOperationAnnotationResolvedLocations from the JSON of an operation annotation.
///
/// The entry is a list of { "buffer": id, "ranges": base64 of a format::ResourceValueRange array }.
/// Invalid entries are skipped with a warning.
ResolvedLocationsMap ReadResolvedLocationsAnnotation(const std::string& annotation);

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

#endif // GFXRECON_DECODE_VULKAN_RESOLVED_LOCATIONS_H

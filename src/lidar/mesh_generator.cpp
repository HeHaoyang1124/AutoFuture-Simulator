/*
 * Copyright (c) 2026 何昊阳(He Haoyang) <hehaoyang1124@outlook.com>
 * Licensed under MIT License
 *
 * mesh_generator — GLB mesh loading for the lidar scene.
 */

#include "mesh_generator.hpp"

#include <vector>

#include <gz/common/Console.hh>
#include <gz/common/Mesh.hh>
#include <gz/common/MeshManager.hh>
#include <gz/common/SubMesh.hh>
#include <gz/math/Vector3.hh>

namespace blgz {
    std::vector<Vertex> LoadMeshVertices(const std::string &uri,
                                         const float default_reflectance) {
        // === 0. Load material (reflectance) ===
        const auto materials = ParseGlbMaterials(uri);

        // === 1. Load mesh ===
        const gz::common::Mesh *mesh = gz::common::MeshManager::Instance()->Load(uri);
        if (!mesh) {
            gzerr << "LoadMeshVertices: failed to load mesh URI [" << uri << "]" << std::endl;
            return {};
        }

        // === 2. Iterate sub-meshes ===
        std::vector<Vertex> result;
        for (unsigned int sub_mesh_index = 0; sub_mesh_index < mesh->SubMeshCount(); ++sub_mesh_index) {
            const auto sub_mesh = mesh->SubMeshByIndex(sub_mesh_index).lock();

            // skip if sub-mesh is not valid
            if (!sub_mesh) continue;
            // skip if not triangle mesh
            if (sub_mesh->SubMeshPrimitiveType() != gz::common::SubMesh::TRIANGLES) continue;

            // get reflectance if present
            const auto material_index = sub_mesh->GetMaterialIndex();
            const float reflectance = material_index.has_value() &&
                                      material_index.value() < materials.size()
                                          ? materials[material_index.value()].reflectance
                                          : default_reflectance;

            // extract triangle vertices (position + unit normal)
            const unsigned int index_count = sub_mesh->IndexCount();
            for (unsigned int i = 0; i < index_count; ++i) {
                const auto vertex_index = static_cast<unsigned int>(sub_mesh->Index(i));
                gz::math::Vector3d pos = sub_mesh->Vertex(vertex_index);
                gz::math::Vector3d norm = sub_mesh->Normal(vertex_index);
                if (const double length = norm.Length(); length > 1e-8)
                    norm = norm / length;

                result.push_back({
                    .pos = {
                        static_cast<float>(pos.X()),
                        static_cast<float>(pos.Y()),
                        static_cast<float>(pos.Z())
                    },
                    .norm = {
                        static_cast<float>(norm.X()),
                        static_cast<float>(norm.Y()),
                        static_cast<float>(norm.Z())
                    },
                    .reflectance = reflectance
                });
            }
        }

        if (result.empty()) {
            gzwarn << "LoadMeshVertices: no triangle data extracted from [" << uri << "]" << std::endl;
        }

        return result;
    }
} // namespace blgz

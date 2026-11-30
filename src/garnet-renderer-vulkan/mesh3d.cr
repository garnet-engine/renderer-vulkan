module Garnet::Vulkan
  class Renderer
    private def render_scene_3d(frame : Graphics::Frame3D) : Graphics::Texture
      check
      render_scope do
        shadow = frame.shadow
        shadow_image, bound, cascades = shadow_inputs_3d(frame)
        shadow_texture = prepare(shadow_image)
        shadow_uniforms = (shadow.try(&.shader_transform) || Garnet::Math::Mat4.identity).to_a +
                          [shadow.try(&.bias) || 0_f32, shadow.try(&.strength) || 0_f32,
                           frame.output.value.to_f32, shadow.try(&.shader_mode) || 0_f32]
        edges = frame.edges if frame.output.color?
        ssao = frame.ssao if frame.output.color?
        batches = Graphics::DrawBatch3D.collect(resolve_draws_3d(frame))
        needs_scene_depth = frame.output.color? && batches.any? { |b| b.draw.material.reads_scene_depth? }
        inv_vp = needs_scene_depth ? frame.inverse_view_projection : (frame.view_projection.inverse? || Garnet::Math::Mat4.identity)
        phases = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(batches) : {batches, [] of Graphics::DrawBatch3D}
        split = phases[0].size
        draws = (phases[0] + phases[1]).map do |batch|
          draw = batch.draw
          mesh = draw.mesh
          skin = draw.skin
          joints = skin.try { |pose| upload(pose.binding.joints, @floats) } || @device.empty_skin_3d
          weights = skin.try { |pose| upload(pose.binding.weights, @floats) } || @device.empty_skin_3d
          {batch, upload(mesh.positions, @floats), upload(mesh.indices, @indices),
           mesh.uvs.try { |data| upload(data, @floats) }, mesh.normals.try { |data| upload(data, @floats) },
           prepare(draw.material.texture || Graphics::Drawing.white), joints, weights,
           draw.material.physical_maps.map { |map| {prepare(map.try(&.texture) || Graphics::Drawing.white).handle,
                                                    map.try(&.sampler) || Graphics::Sampler3D.new} }.to_a}
        end
        lighting = frame.environment.uniforms(frame.eye)
        probe = frame.environment.diffuse_probe_uniforms
        spots = frame.environment.spot_uniforms
        scene_env = frame.environment.scene_uniforms
        specular = prepare(frame.environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
        handle = @device.render_3d(frame, draws.size, edges: !edges.nil?, ssao: !ssao.nil?, scene_depth: needs_scene_depth) do |command, descriptors, uniforms, phase|
          if phase == 3
            style = ssao.not_nil!
            eye = frame.eye
            values = frame.inverse_view_projection.to_a + [eye.x, eye.y, eye.z, style.samples.to_f32] +
                     style.settings.to_a + [1_f32 / frame.target.width, 1_f32 / frame.target.height, 0_f32, 0_f32]
            @device.draw_ssao_raw_3d(command, descriptors, uniforms, values)
            next
          end
          if phase == 1
            if style = ssao
              eye = frame.eye
              values = frame.inverse_view_projection.to_a + [eye.x, eye.y, eye.z, style.samples.to_f32] +
                       style.settings.to_a + [1_f32 / frame.target.width, 1_f32 / frame.target.height, 0_f32, 0_f32]
              @device.draw_ssao_blur_3d(command, descriptors, uniforms, frame.target.format, values)
            end
            if style = edges
              eye = frame.eye
              values = frame.inverse_view_projection.to_a + [eye.x, eye.y, eye.z, style.depth_step] +
                       style.settings(frame.outline_scale).to_a + style.premultiplied.to_a +
                       [1_f32 / frame.target.width, 1_f32 / frame.target.height, 0_f32, 0_f32]
              @device.draw_edges_3d(command, descriptors, uniforms, frame.target.format, values)
            end
            next
          end
          draws.each_with_index do |(batch, positions, indices, uvs, normals, texture, joints, weights, maps), index|
            next if (phase == 0) != (index < split)
            @device.draw_3d(command, descriptors, uniforms, batch, frame.view_projection, positions, indices, uvs, normals,
              texture.handle, texture.info.alpha_mode.premultiplied?, lighting, probe, spots, shadow_texture.handle, shadow_uniforms,
              frame.output, joints, weights, maps, frame.target.format, specular.handle, bound,
              {frame.outline_pixels(batch.draw.material), 2_f32 / frame.target.width, 2_f32 / frame.target.height,
               batch.draw.material.outline_distance},
              clip_plane: frame.clip_plane_uniform, flip_cull: frame.flip_cull?,
              inverse_view_projection: inv_vp,
              scene_depth_params: StaticArray[1_f32 / frame.target.width, 1_f32 / frame.target.height, batch.draw.material.soft_depth, -1_f32],
              cascade_shadows: cascades, scene_env: scene_env)
          end
        end
        target = frame.target
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        texture(track(handle, info))
      end
    end
  end
end

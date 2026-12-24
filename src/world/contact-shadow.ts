import { CircleGeometry, Mesh, MeshBasicMaterial } from 'three';

const disc = new CircleGeometry(0.5, 24).rotateX(-Math.PI / 2);

/** 실시간 그림자 대신 물체 아래에 까는 둥글고 흐린 그림자. 크기의 단위는 m이다. */
export function createContactShadow(width: number, depth: number, opacity = 0.62): Mesh {
  const material = new MeshBasicMaterial({ color: '#1a0f1c', transparent: true, opacity, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vSpot;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvSpot = position.xz * 2.0;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vSpot;')
      .replace('#include <opaque_fragment>', 'diffuseColor.a *= pow(smoothstep(1.0, 0.0, length(vSpot)), 1.4);\n#include <opaque_fragment>');
  };
  const shadow = new Mesh(disc, material);
  shadow.scale.set(width, 1, depth);
  shadow.position.y = 0.025;
  shadow.renderOrder = 9;
  return shadow;
}

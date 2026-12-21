# Mushroom Warrior — 1:1 Sculta 3D Replica & 25-Joint Skeletal Rig

**[Launch Live Interactive 3D Joint & Animation Studio →](https://bhavuk461.github.io/mushroom-warrior-3d/)**

A 1:1 watertight 3D character built from a 2D concept sketch using **[Sculta](https://github.com/wrong-nebula/sculta)** (pure-Rust headless polyhedral modeling engine) and upgraded into a fully rigged, animation-ready **glTF 2.0 Skinned Armature** (`mushroom_knight_rigged.glb`) for Blender, Godot, Unity, Unreal Engine, and Three.js.

---

## Original 2D Sketch vs. 3D Model

| Original Concept Sketch | Sculta 3D Front Render | 4-View Orthographic & Iso |
| :---: | :---: | :---: |
| ![Original Sketch](./sketch/Screenshot%202026-12-21%20144411.png) | ![3D Front Render](./renders/front.png) | ![Quad View Render](./renders/quad.png) |

---

## Features
- **Watertight Sculta Geometry (`mushroom_knight.sculta`)**: 89 manifold solid parts + 11 instanced grip ribs (`WT=ok, NM=0, B=0`), including 72 3D radial mushroom gills, surface-conforming cross-chest baldric straps & metal buckles, inverted-V split tunic skirt, 9-layer criss-cross forearm bandages, leather hip satchel, 3 silver belt vials, and a diagonal bandaged greatsword scabbard housing a **full drawable forged steel greatsword blade**.
- **25-Bone Skeletal Armature (`mushroom_knight_rigged.glb`)**:
  - Core spine & bouncy cap: `root → hips → spine → chest → neck → head → cap`
  - Articulated arms: `shoulder_L/R → upper_arm_L/R → forearm_L/R → hand_L/R`
  - Articulated legs: `thigh_L/R → shin_L/R → foot_L/R`
  - Secondary props & weapon sockets: `pouch_R`, `vials_L`, `scabbard → sword` (local `+X` slides the greatsword cleanly out of the scabbard bore)
- **4 Built-In Animation Clips**: `Idle`, `Walk`, `Sword_Draw`, and `Jump_CapBounce` (default bind pose matches the 1:1 sketch pose).
- **Interactive Web 3D Studio (`index.html`)**: Orbit/inspect on desktop or mobile, compare against the original sketch, toggle the 25-bone X-Ray skeleton overlay, scrub animations, slide the sword out of the scabbard, pose individual joints, and export custom keyframe JSON.

---

## Rebuild From Source
```bash
# 1. Compile watertight 3D mesh with Sculta
sculta eval --strict --scene --out mushroom_knight_sculta.glb mushroom_knight.sculta

# 2. Rig into 25-joint glTF 2.0 Skinned Armature + 4 animation clips
node rig_character.mjs
```

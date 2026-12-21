# Sculta 3D Character Showcase — Frog Druid & Mushroom Warrior (1:1 Replicas + Skeletal Rigs)

**[Launch Live Interactive 3D Joint & Animation Studio →](https://bhavuk461.github.io/mushroom-warrior-3d/)**

Direct links:
- **Frog Druid (28-Bone Rig + Glowing Staff):** https://bhavuk461.github.io/mushroom-warrior-3d/?char=frog&sketch=1
- **Mushroom Warrior (25-Bone Rig + Drawable Greatsword):** https://bhavuk461.github.io/mushroom-warrior-3d/?char=mushroom&sketch=1

Watertight 1:1 3D character replicas sculpted from 2D concept sketches using **[Sculta](https://github.com/wrong-nebula/sculta)** and upgraded into fully skinned, animation-ready **glTF 2.0 Armatures** for Blender, Godot, Unity, Unreal Engine, and Three.js.

---

## 1. Frog Druid / Shaman Warrior (`frog_druid_rigged.glb`)

| Original 2D Sketch | Sculta 3D Front Render | 4-View Orthographic & Iso |
| :---: | :---: | :---: |
| ![Frog Druid Sketch](./sketch/Screenshot%202026-12-21%20152141.png) | ![Frog Druid Front](./renders_frog/front.png) | ![Frog Druid Quad](./renders_frog/quad.png) |

- **110 Watertight Parts + 89 Instances (`WT=ok, NM=0, B=0`, 74,186 tris)**: Broad amphibian cranium with bulging golden-eyed lidded sockets & horizontal pupils, warm cream vocal throat sac, 3D raised druidic spiral tattoos across neck/chest/shoulder/bicep, asymmetrical white cloth chest wraps, stitched russet leather baldric sash & herb pouch with dangling acorns, golden ring belt buckle, silver pointed loin guard, 3 clustered hip acorns with caps, 3-tier jagged 3D green leaf skirt beneath hand-stitched overlapping leather hide aprons, asymmetric right ankle wrap, large webbed frog feet with golden suction toe pads, and a gnarled root staff with 3 broad flowing tattered cloth streamers, glowing emissive amber crystal, and 6 floating magic embers.
- **28-Bone Skeletal Rig & 4 Clips**: Includes living **`throat_sac`** pulse bone, hand-locked **`staff`** bone, flowing **`staff_ribbon_1`/`2`**, orbiting **`crystal_motes`**, curling **`fingers_R`**, and dangling **`acorns_R`** / **`herb_bag_L`**. Animations: `Idle_Shaman`, `Walk_Stalk`, `Cast_Spell`, `Frog_Leap`.

---

## 2. Mushroom Warrior (`mushroom_knight_rigged.glb`)

| Original 2D Sketch | Sculta 3D Front Render | 4-View Orthographic & Iso |
| :---: | :---: | :---: |
| ![Mushroom Sketch](./sketch/Screenshot%202026-12-21%20144411.png) | ![Mushroom Front](./renders/front.png) | ![Mushroom Quad](./renders/quad.png) |

- **89 Watertight Parts + 11 Instances (`WT=ok, NM=0, B=0`, 43,600 tris)**: Organic sage mushroom cap with 72 3D radial gills, deadpan face, upturned V-neck forest-teal tunic with inverted-V split skirt, cross-chest leather harness & buckles, 9-layer forearm bandages, hip pouch, 3 silver canisters, and a bandaged greatsword scabbard with a **full drawable forged steel blade**.
- **25-Bone Skeletal Rig & 4 Clips**: Includes bouncy **`cap`** bone and local-axis drawable **`sword`** socket. Animations: `Idle`, `Walk`, `Sword_Draw`, `Jump_CapBounce`.

---

## Rebuild From Source
```bash
# Frog Druid
sculta eval --strict --scene --out frog_druid_sculta.glb frog_druid.sculta
node rig_frog_druid.mjs

# Mushroom Warrior
sculta eval --strict --scene --out mushroom_knight_sculta.glb mushroom_knight.sculta
node rig_character.mjs
```

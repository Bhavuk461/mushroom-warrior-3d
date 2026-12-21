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

- **High-Detail Organic Sculpt & Procedural PBR Textures (`23 PBR SkinnedMeshes`, 493k tris)**: Digitally sculpted amphibian head with heavy hooded eyelids and wet glossy golden-amber irises with crisp horizontal bean pupils, warm cream vocal throat sac, seamless calligraphic druidic spiral tattoos across neck/chest/shoulder/bicep, tailored SDF-conformed woven linen diagonal chest wraps & flush criss-cross arm/shin bandages, hand-stitched russet leather baldric sash & rumpled herb pouch, dark mahogany waist belt with carved concentric bone medallion buckle, silver-grey fur pelt loin tab, 6 two-tone cinnamon-and-cream seed gourds with wooden cork spouts, draped weathered hand-stitched suede hide aprons over 96 curved 3D veined botanical reed/willow leaves, sleek 3-fingered webbed amphibian hands with golden pads, large splayed webbed feet with bony inner ankle spurs, and a multi-strand braided gnarled driftwood staff with carved spiral wood whorls, tight irregular tan cloth binding, 3 broad tattered notched ribbons, root-clasped translucent glowing raw-amber crystal, and 5 floating magic droplets.
- **28-Bone Skeletal Rig & 4 Clips**: Includes living **`throat_sac`** pulse bone, hand-locked **`staff`** bone, billowing **`staff_ribbon_1`/`2`**, orbiting **`crystal_motes`**, curling **`fingers_R`**, and swinging **`acorns_R`** / **`herb_bag_L`**. Animations: `Idle_Shaman`, `Walk_Stalk`, `Cast_Spell`, `Frog_Leap`. Rendered with Three.js `RoomEnvironment` PBR image-based lighting.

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
# Frog Druid (High-Detail Organic Sculpt + Procedural PBR + 28-Bone glTF Rig)
python sculpt_frog/assemble_rig_frog.py

# Mushroom Warrior (Sculta + 25-Bone glTF Rig)
sculta eval --strict --scene --out mushroom_knight_sculta.glb mushroom_knight.sculta
node rig_character.mjs
```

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

- **High-Detail Organic Sculpt & Pixel-Art Textures (`23 Pixel-Art SkinnedMeshes`, 487k tris)**: Every organic mesh and garment (head, eyes, torso/shoulders/tattoos, articulated 3-fingered hands, splayed webbed feet, diagonal woven linen chest wraps & criss-cross limb bandages, hand-stitched russet leather baldric & herb pouch, mahogany waist belt & carved bone buckle, silver fur tab, two-tone seed gourds, weathered suede aprons, 96 veined reed leaves, braided gnarled driftwood staff, tan wrap, tattered ribbons, and glowing raw-amber crystal) is UV-mapped and baked to crisp `GL_NEAREST` pixel-art textures at consistent world-space texel density (`~1.8–2.5 px/cm`), using curated hue-shifted palettes, 4×4 Bayer ordered dithering, and ink-preserving 1px sketch lines.
- **Stylized Pixel-Art Cel Shading & Retro Screen Modes**: Live Three.js studio includes interactive **Cel Shading** (4-band hue-shifted cool-teal shadow → warm-honey highlight with screen-aligned 4×4 Bayer-dithered shadow terminators + warm amber crystal rim bounce), **Ink Rim** contour toggle, and **Screen: HD 1x / Pixel 2x / Pixel 3x** nearest-neighbor pixel viewport modes (plus URL presets `?cel=0|1&ink=0|1&px=1|2|3`).
- **28-Bone Skeletal Rig & 4 Clips**: Includes exact FK floor-locked foot tracking (`ALL-VERT min_foot_y = +0.0001 m`, zero ground clipping), per-panel leg-tracking skirt/leaf weights (zero leg-through-cloth phasing), living **`throat_sac`** pulse bone, hand-locked **`staff`** bone, billowing **`staff_ribbon_1`/`2`**, orbiting **`crystal_motes`**, curling **`fingers_R`**, and swinging **`acorns_R`** / **`herb_bag_L`**. Animations: `Idle_Shaman`, `Walk_Stalk`, `Cast_Spell`, `Frog_Leap`.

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

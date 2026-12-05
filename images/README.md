# Test images

| Folder | What goes here |
|---|---|
| `paper_like/` | Scenes similar to the paper's figures, for the reproduction: one with strong sun/shadow (Fig. 2) and a well-exposed daylight reference. Note the source of every image that is not ours. |
| `dim_light/` | 4 photos taken in dim light (indoor, night street, backlit, mixed light), not all our own. The Fig. 4 one-colour-dominant scenes (blue: `night_street_prague`, red: `backlit_red`) live here too, to avoid duplicate files. |

Keep each image under ~3 MB. Use PNG or high-quality JPEG:
the paper notes that Retinex amplifies JPEG compression artifacts.

Preparation: all images are downscaled to ~810 px long side; PNG for RAW-derived images.

## Sources and credits

| File | Content | Source / credit | Licence |
|---|---|---|---|
| `dim_light/night_street_prague.png` | Týn Church, Prague at night, blue-dominant (Fig. 4) | Photo: İbrahim Kaan Yurtseven | Used with permission |
| `dim_light/indoor_mixed_light.jpg` | Dim room, warm lamp + cool blue window light | Pexels, user phoebe-buffay, https://www.pexels.com/photo/35601510/ | Pexels licence (free to use; credit given voluntarily) |
| `dim_light/backlit_red.jpg` | Backlit silhouette in red light, red-dominant (Fig. 4) | Pexels, user karikittlaus, https://www.pexels.com/photo/18441518/ | Pexels licence (free to use; credit given voluntarily) |
| `dim_light/fairy_lights.jpg` | Coloured fairy lights, mostly dark (mixed light) | Pexels, user sejio402, https://www.pexels.com/photo/6381046/ | Pexels licence (free to use; credit given voluntarily) |
| `paper_like/sun_shadow_alps.png` | Alps, strong sun/shadow (Fig. 2) | Photo: İbrahim Kaan Yurtseven | Used with permission |
| `paper_like/daylight_genoa.png` | Genoa in daylight; well-exposed scene, checks that MSRCR keeps tone and colour on a normal image | Photo: İbrahim Kaan Yurtseven | Used with permission |

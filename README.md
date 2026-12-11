# Concept Brute

Fast, dirty, artistic.


Made for my own personal use. I have over 12 years of painting experience and I like painting mostly on 1 layer without use of digital things that make painting feel like 'editing'.

If you are looking for '[insert painting software] killer' that's not it. 
If you are looking for a way to paint and have fun while doing it. That's the app.

## Features

- WebGL2 shaders. Brushes for oil / sumi-e / dry media / watercolors / wireframe / default (stamp based) ++

![img](./imgs/brushes.jpg)

- Smudges: default, dry smudge, water, knife, navier stokes ++

![img](./imgs/smudges.jpg)

- Pigment mixing (Y+B=G) and artist friendly color spaces: OKLCH, OKLAB, RYB

![img](./imgs/OKLCH_spaces.jpg)

- Procedural Color Palette. Global Illumination calculation based on an image data. [similar to a skybox affecting environment. RTX on/off]

![img](./imgs/RTX_ON_OFF.jpg)

- Procedural Canvas generation with Height Map, Pores, Fibers.

![img](./imgs/surface_creator_1.jpg)

- 'n-stroke' Timelapse. Meaning timelapse is not based on time spend, but on amount of strokes that has been done (with undo calcualtions). You can watch the timelapse as it happening. You can export in GIF and it auto trims it to 30 sec max with 10 FPS with under 2MB so it is easy to share online. OR you can just fully export full length .h264 .mp4 in any framerate you want.

![img](./imgs/timelapse_recorder.jpg)

- Perspective helpers, that are not 'amount of vanishing points' but actual camera lens and its settings

![img](./imgs/Camera.jpg)

- It is a meme... but you can program your brushes to do conditional crazy things... It is 'scratch'-like node based programming.

![img](./imgs/Programmable_brushes.jpg)

- Projects are stored as IndexDB, so locally in your browser. I have almost 3 GB of data. With projects being relatively low in size and fast to load.

![img](./imgs/settings.jpg)

- Layer version control. Even though I'm one layer andy, I still like to make backups. So layers 'checkpoint' system and branches.

![img](./imgs/layer_control.jpg)

- Smart palette extraction from an image. Colors have epic battle royale behind the scenes and give you the most important and unique 12 colors from a picture.

- There is no way to paste your image into the painting layer... paint it by hand. There is no way to hide image layer from the recording as well, so you can't just trace stuff with no evidence. [you can be smart and just manually snap frames after hinding the image layer, but that's a masive 'tism' levels, so you earn it at this point]

- Speed sliders, lazy mouse (also transforms into line tool), fast liquify, patterns, stencils, 4 different erasers (sub tools have their own erasers), selections, infinite canvas, other stuff that I forgot. 

- All hotkeys are my hotkeys I use, so... yeah...


## BEWARE

Some features might be completely bugged, because I don't use them, so they never get tested. Features such as: Mobile, touch displays, layer interactions, lasso, stencils, undo / redo (in some cases).

I tried to figure out more optimisations, but things might be cooked anyway. Mainly it is me offloading 12 years of struggling with painting apps to showcase features I like. If you are like 'Omg that's so peak, but I need it in actual feature complete package like photoshop / moko / csp... all code is open, ideas are here, formulas are here.

## Run ONLINE

Link: https://seelnon.github.io/concept-brute/

That's how I painted all of my things. From this link.

## Run locally

```bash
git clone https://github.com/seelnon/concept-brute.git
cd concept-brute
npm install
npm run dev
```

Open the local URL printed by Vite. To create a production build, run `npm run build`.

## Inspiration

- [Fluid Paint by David Li](https://david.li/paint/) — inspiration for the fluid-paint interaction (ctrl+1 brush).

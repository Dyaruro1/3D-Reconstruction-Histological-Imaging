# Pipeline de Interpolacion Histologica (Detalle Completo)

Este documento describe, en detalle y en terminos practicos, el pipeline activo en la carpeta `histo_diffusion` despues de la limpieza a flujo de interpolacion.

## 1. Objetivo del modelo

El objetivo es reconstruir cortes histologicos faltantes entre dos cortes reales conocidos.

- Entrada principal: corte superior `I_top` y corte inferior `I_bottom`.
- Salida principal: corte intermedio estimado `I_mid`.

En lugar de interpolar pixeles directamente, el sistema interpola en espacio latente y usa difusion condicionada para refinar el resultado, logrando coherencia anatomica y de textura.

## 2. Archivos activos y rol de cada uno

- `train_interpolation_diffusion.py`
  - Dataset de tripletas `(top, mid_gt, bottom)`.
  - Entrenamiento de la rama de interpolacion.
  - Inferencia DID recursiva para rellenar intervalos completos.
- `model.py`
  - Componentes base de difusion (VAE, UNet, scheduler, text encoder).
  - Carga del prior SwinIR congelado.
  - Implementacion de `IRControlNet` entrenable.
- `infer_slerp.py`
  - Inferencia pairwise entre dos cortes.
  - Variante con tiling para menor uso de VRAM.

## 3. Arquitectura general

La arquitectura se divide en dos partes:

1. Bloque base congelado (backbone de difusion)
- VAE (encoder/decoder) de Stable Diffusion 2.1.
- UNet de Stable Diffusion 2.1.
- CLIP text encoder con prompt vacio.
- Scheduler DDPM.

2. Bloque entrenable (control de dominio)
- `IRControlNet`: copia del encoder y middle block del UNet, con una entrada modificada de 8 canales.
- Zero-convs para inyectar control residual en los bloques down y mid del UNet.

## 4. Espacios y tensores clave

Si una imagen de entrada es `B x 3 x H x W`:

1. VAE encoder produce latent aproximado `B x 4 x H/8 x W/8`.
2. El ControlNet recibe concatenacion por canal:
- `z_t` (latente ruidoso): 4 canales
- `c_RM` (latente condicion): 4 canales
- Total: 8 canales `B x 8 x H/8 x W/8`

Regla de padding:

- Antes de VAE, se aplica `pad_to_multiple(64)` para asegurar divisibilidad y estabilidad espacial de latentes.

## 5. Formula de entrenamiento (objetivo)

El modelo se entrena para prediccion de ruido epsilon.

Objetivo:

$$
\mathcal{L} = \mathbb{E}_{z_0,\epsilon,t}\left[\lVert \epsilon - \epsilon_\theta(z_t, t, c_{RM}) \rVert_2^2\right]
$$

donde:

- $z_0$: latent limpio objetivo.
- $\epsilon \sim \mathcal{N}(0, I)$: ruido gaussiano real.
- $t$: timestep de difusion.
- $z_t$: latent ruidoso en el paso $t$.
- $c_{RM}$: condicion latente derivada del prior SwinIR.

## 6. Pipeline de entrenamiento de interpolacion (paso a paso)

La funcion central es `_interpolation_diffusion_loss`.

### Paso 1. Cargar tripleta del batch

Se reciben:

- `img_top`
- `img_mid_gt`
- `img_bottom`

Todas en rango `[0,1]` como tensores RGB.

### Paso 2. Padding a multiplo de 64

Se aplica a top, mid_gt, bottom para mantener consistencia espacial en todo el pipeline latente.

### Paso 3. Generar prior visual de punto medio (`irm_mid`)

Se ejecuta `SwinIR` congelado con tolerancia de firma:

- `swinir(top, bottom)`
- o `swinir(cat(top,bottom))`
- o fallback `swinir((top+bottom)/2)`

Luego se ajusta resolucion si fuera necesario.

### Paso 4. Codificacion VAE

Con VAE congelado:

- `z_top = E(img_top)`
- `z_mid_gt = E(img_mid_gt)`
- `z_bottom = E(img_bottom)`
- `c_rm_mid = E(irm_mid)`

Nota:

- Se usa modo de la posterior (`posterior.mode()`) para reducir varianza y mejorar estabilidad temprana.

### Paso 5. Muestrear timestep y ruido compartido

- Se toma `t` aleatorio por muestra en el rango del scheduler.
- Se toma un ruido `eps` gaussiano.
- Ese mismo `eps` se usa para top, bottom y mid_gt.

Motivo:

- Mantener una geometria de ruido consistente al construir el punto medio latente ruidoso.

### Paso 6. Difusion hacia adelante en endpoints

- `z_top_t = add_noise(z_top, eps, t)`
- `z_bottom_t = add_noise(z_bottom, eps, t)`

### Paso 7. Interpolacion esferica en latente ruidoso

Se calcula:

- `z_mid_t = slerp(z_top_t, z_bottom_t, 0.5)`

Slerp evita artefactos tipicos de interpolacion lineal en espacios latentes de alta dimension.

Formula de Slerp:

$$
\mathrm{Slerp}(v_0,v_1,\alpha)=
\frac{\sin((1-\alpha)\theta)}{\sin\theta}v_0+
\frac{\sin(\alpha\theta)}{\sin\theta}v_1,
\quad
\theta=\arccos\left(\frac{v_0\cdot v_1}{\|v_0\|\|v_1\|}\right)
$$

Con fallback a interpolacion lineal cuando `sin(theta)` es muy pequeno.

### Paso 8. Construir entrada condicionada para ControlNet

- `z_cat = cat([z_mid_t, c_rm_mid], dim=1)` -> 8 canales.
- `cond` = embedding de texto vacio repetido para el batch.

### Paso 9. Forward por ControlNet

`IRControlNet` produce:

- `control_down`: lista de residuos para skip/down blocks.
- `control_mid`: residuo para middle block.

Los zero-convs, inicialmente en cero, hacen que al inicio la red no perturbe de forma agresiva al UNet base.

### Paso 10. Forward por UNet congelado con control residual

UNet recibe:

- `z_mid_t` como sample principal.
- `t`.
- `cond` vacio.
- residuos `control_down` y `control_mid`.

Salida:

- `eps_pred`.

### Paso 11. Perdida y optimizacion

- Loss = `MSE(eps_pred, eps)`.
- Backprop actualiza solo `controlnet.parameters()`.

## 7. Que se entrena y que no se entrena

Entrenable:

- `IRControlNet` completo (incluye zero-convs y capas copiadas del UNet encoder/mid).

Congelado:

- VAE
- UNet principal
- CLIP text encoder
- SwinIR

Este diseno protege el conocimiento generativo base y aprende solo la adaptacion de control al dominio histologico.

## 8. Inferencia de un midpoint (DID base)

Funcion: `infer_mid_slice`.

### Flujo

1. Codificar `img_top` y `img_bottom` con VAE.
2. Generar `irm_mid` con SwinIR y codificar a `c_rm_mid`.
3. Definir scheduler con `steps` (tipicamente 50).
4. Tomar `t_max` (primer timestep de la secuencia).
5. Agregar ruido compartido a `z_top` y `z_bottom` en `t_max`.
6. Interpolar con Slerp para obtener latent inicial intermedio `latents`.
7. Ejecutar bucle DDPM inverso:
   - construir `z_cat = cat(latents, c_rm_mid)`
   - ControlNet -> residuos
   - UNet -> `eps_pred`
   - scheduler.step -> `latents` del paso siguiente
8. Decodificar latent final con VAE decoder.
9. Quitar padding y devolver imagen en `[0,1]`.

## 9. Inferencia DID recursiva (relleno de secuencia completa)

Funcion: `did_recursive_fill`.

Dado un intervalo de indices `[left, right]`:

1. Si no hay huecos (distancia <= 1), termina.
2. Calcula `mid = floor((left + right)/2)`.
3. Si `mid` no existe, lo infiere con `infer_mid_slice`.
4. Repite recursivamente en `[left, mid]` y `[mid, right]`.

Ejemplo:

- Con endpoints 0 y 20:
  - genera 10
  - luego 5 y 15
  - luego 2,7,12,17
  - etc.

Resultado:

- Poblacion consistente de todos los enteros intermedios.

## 10. Script `infer_slerp.py` y diferencias practicas

`infer_slerp.py` implementa inferencia pairwise detallada y utilidades de memoria:

- version estandar `interpolate_slice`
- version tiled `interpolate_slice_tiled` para imagenes grandes
- `match_color` para ajustar estadisticas de color del resultado

Ademas, interpola tanto:

- latente de contenido `z_interp`
- latente de condicion `c_interp`

lo cual puede mejorar continuidad tonal y estructural en algunas configuraciones.

## 11. Hiperparametros relevantes

Entrenamiento (`train`):

- `--train_gaps`, `--val_gaps`: define separaciones entre cortes usadas para construir tripletas.
- `--batch_size`: bajo en caso de VRAM limitada.
- `--train_crop_size`: permite entrenamiento por parches.
- `--max_steps`: cantidad de pasos de optimizacion.
- `--lr`: tasa para AdamW.
- `--precision`: precision de entrenamiento.

Inferencia (`infer_did`):

- `--steps`: pasos de denoising DDPM (usualmente 50).
- `--alpha`: peso de Slerp (0.5 midpoint exacto).
- `--seed`: reproducibilidad del ruido inicial.

## 12. Intuicion del metodo

El sistema combina tres ideas:

1. Prior anatomico/visual (`SwinIR`) para estabilizar textura y color.
2. Interpolacion semantica en latente (Slerp) para ubicar un punto medio plausible.
3. Refinamiento generativo por difusion condicionada para convertir ese punto latente en imagen histologica realista.

No es una simple mezcla de imagenes: es una reconstruccion guiada por modelo generativo y condicion estructural.

## 13. Pseudocodigo compacto

```text
for batch in dataloader:
    top, mid_gt, bottom = batch

    top, mid_gt, bottom = pad64(top), pad64(mid_gt), pad64(bottom)

    irm_mid = swinir_prior(top, bottom)

    z_top    = VAE.encode(top)
    z_mid_gt = VAE.encode(mid_gt)
    z_bottom = VAE.encode(bottom)
    c_mid    = VAE.encode(irm_mid)

    t   = sample_timestep()
    eps = sample_noise()

    z_top_t    = q_sample(z_top, eps, t)
    z_bottom_t = q_sample(z_bottom, eps, t)

    z_mid_t = slerp(z_top_t, z_bottom_t, 0.5)

    z_cat = concat(z_mid_t, c_mid)
    ctrl_down, ctrl_mid = ControlNet(z_cat, t, empty_text_cond)

    eps_pred = UNet(z_mid_t, t, empty_text_cond, ctrl_down, ctrl_mid)

    loss = mse(eps_pred, eps)
    backprop_only_controlnet(loss)
```

## 14. Consideraciones operativas

- `KAIR_ROOT` debe apuntar a carpeta con `models/network_swinir.py`.
- Los nombres de archivos de slices deben contener indices numericos parseables.
- Para estabilidad:
  - mantener regla de padding multiplo de 64,
  - usar learning rate conservador,
  - monitorear `val/loss`.

## 15. Resumen final en una frase

El entrenamiento aprende a predecir ruido en un latent intermedio construido por Slerp entre endpoints ruidosos, condicionado por un prior SwinIR codificado en latente, usando UNet/VAE congelados y afinando unicamente la rama ControlNet para el dominio histologico.

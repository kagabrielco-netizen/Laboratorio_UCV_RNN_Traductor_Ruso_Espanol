# Laboratorio RNN/LSTM - Traductor Ruso → Español

## Descripción
Traductor básico Ruso → Español usando una arquitectura Seq2Seq 
(Encoder-Decoder) basada en redes LSTM.

## Dataset
Dataset propio incluido en el notebook, ampliado de 50 a 70 pares de 
frases ruso-español para el reto experimental.

## Resultados del entrenamiento
<img width="534" height="354" alt="image" src="https://github.com/user-attachments/assets/5cc6b3e6-d949-44ae-8752-08c3fb215bcb" />

 <img width="531" height="344" alt="image" src="https://github.com/user-attachments/assets/63d9ab59-bc92-4e48-a993-a7c8429c297f" />


## Pruebas de traducción (frases del dataset)

<img width="1040" height="185" alt="image" src="https://github.com/user-attachments/assets/08a31efd-322c-4d5c-b02e-b73683f24671" />

## Reto: Ampliación del dataset y reentrenamiento

### 20 frases nuevas agregadas

```python
new_pairs = [
    ('где ты', 'dónde estás'),
    ('сколько это стоит', 'cuánto cuesta esto'),
    ('я не знаю', 'no sé'),
    ('это хорошо', 'esto está bien'),
    ('это плохо', 'esto está mal'),
    ('я хочу спать', 'tengo sueño'),
    ('я хочу пить', 'tengo sed'),
    ('мне нужна помощь', 'necesito ayuda'),
    ('который час', 'qué hora es'),
    ('какая сегодня погода', 'qué clima hace hoy'),
    ('я не говорю по-русски', 'no hablo ruso'),
    ('говори медленнее', 'habla más despacio'),
    ('повтори, пожалуйста', 'repite por favor'),
    ('я не понял', 'no entendí'),
    ('это вкусно', 'esto es delicioso'),
    ('я иду домой', 'voy a casa'),
    ('он мой друг', 'él es mi amigo'),
    ('она моя сестра', 'ella es mi hermana'),
    ('мне холодно', 'tengo frío'),
    ('мне жарко', 'tengo calor'),
]
```

Dataset ampliado: de 50 a **70 frases** en total.

### Resultados de las 20 frases nuevas (modelo reentrenado)

| Frase (ruso) | Traducción esperada | Traducción del modelo | ¿Correcta? |
|---|---|---|---|
| где ты | dónde estás | dónde estás | ✅ |
| сколько это стоит | cuánto cuesta esto | cuánto cuesta esto | ✅ |
| я не знаю | no sé | no sé | ✅ |
| это хорошо | esto está bien | esto está bien | ✅ |
| это плохо | esto está mal | esto está mal | ✅ |
| я хочу спать | tengo sueño | tengo sueño | ✅ |
| я хочу пить | tengo sed | quiero agua | ❌ |
| мне нужна помощь | necesito ayuda | me gusta el café | ❌ |
| который час | qué hora es | lo siento | ❌ |
| какая сегодня погода | qué clima hace hoy | hoy hace frío | ❌ |
| я не говорю по-русски | no hablo ruso | no entiendo | ❌ |
| говори медленнее | habla más despacio | lo siento | ❌ |
| повтори, пожалуйста | repite por favor | por favor | ❌ |
| я не понял | no entendí | no sé | ❌ |
| это вкусно | esto es delicioso | esto es barato | ❌ |
| я иду домой | voy a casa | estoy en la *(incompleto)* | ❌ |
| он мой друг | él es mi amigo | nos vemos | ❌ |
| она моя сестра | ella es mi hermana | cuánto cuesta | ❌ |
| мне холодно | tengo frío | me gusta el café | ❌ |
| мне жарко | tengo calor | estoy mal | ❌ |

**Resultado: 6/20 correctas (30%).**

### Comparación antes/después de ampliar el dataset

Antes de ampliar el dataset (50 frases), el modelo traducía con buena precisión 
las frases vistas en entrenamiento, gracias a la memorización favorecida por 
un dataset pequeño.

Después de ampliar el dataset a 70 frases, se probaron las 20 frases nuevas y 
solo 6 de 20 (30%) se tradujeron correctamente. Las 14 incorrectas no fueron 
errores "cercanos" al significado real, sino traducciones completamente ajenas 
(ej. "мне нужна помощь" se tradujo como "me gusta el café"), e incluso una 
frase quedó incompleta ("я иду домой" → "estoy en la").

### ¿El modelo aprendió o memorizó?

El modelo memorizó patrones en lugar de aprender el idioma. La prueba está en 
que, al aumentar la variedad de frases, su desempeño cayó notablemente (de 
casi perfecto a 30% en frases nuevas), y sus errores no son "casi correctos" 
sino asociaciones arbitrarias con frases que sí memorizó. Un modelo que 
realmente entendiera ruso generalizaría el significado incluso con 
combinaciones nuevas de palabras conocidas; este modelo, al ver una 
combinación distinta a las que memorizó, falla por completo.

### Pregunta central

> ¿Qué tan lejos está este modelo de ser un traductor real y qué cambios técnicos se necesitarían para mejorarlo?

Este modelo está muy lejos de ser un traductor real. Con el dataset ampliado 
(70 frases), solo tradujo correctamente el 30% de las frases nuevas, y sus 
errores no fueron aproximaciones sino asociaciones completamente ajenas al 
significado original, lo que confirma que memoriza en vez de comprender el 
idioma.

Para acercarse a un traductor real necesitaría: un dataset de millones de 
pares de frases (no decenas), una arquitectura con mecanismo de **atención** 
(o directamente un Transformer) que le permita relacionar palabras específicas 
entre ambos idiomas en vez de comprimir toda la frase en un solo vector de 
contexto, y mucho mayor poder de cómputo para entrenar durante más tiempo sin 
sobreajustar.

## Preguntas de análisis

1. **¿Qué es una secuencia en el contexto de redes neuronales recurrentes?**
Es un conjunto ordenado de elementos (palabras, letras) donde el orden importa, como una oración.

2. **¿Qué diferencia existe entre una RNN simple y una LSTM?**
La LSTM tiene "compuertas" que le permiten recordar u olvidar información a largo plazo, mientras la RNN simple pierde memoria en secuencias largas.

3. **¿Qué función cumple el encoder?**
Lee la frase de entrada (ruso) y la comprime en un vector de contexto que resume su significado.

4. **¿Qué función cumple el decoder?**
Toma ese vector de contexto y genera la frase de salida (español) palabra por palabra.

5. **¿Por qué se usan los tokens `<start>` y `<end>`?**
Le indican al decoder cuándo empezar a generar y cuándo detenerse.

6. **¿Por qué el modelo funciona mejor con frases que ya vio durante el entrenamiento?**
Porque con un dataset tan pequeño, el modelo tiende a memorizar patrones exactos en vez de generalizar el idioma.

7. **¿Qué dificultades presenta traducir del ruso al español?**
Diferencias gramaticales (declinaciones, orden de palabras) y falta de correspondencia directa entre muchas palabras y expresiones.

8. **¿Por qué este enfoque fue importante antes de la aparición de Transformers?**
Porque fue de los primeros en permitir traducir secuencias completas (no palabra por palabra aislada), sentando las bases de la traducción automática moderna.

9. **¿Por qué este modelo no puede competir con Google Translate o DeepL?**
Porque esos usan Transformers entrenados con millones de frases, mientras este modelo solo vio un puñado de ejemplos.

10. **¿Qué necesitaría mejorar para acercarse a un traductor real?**
Un dataset masivo, arquitectura Transformer con mecanismo de atención, y mucho más poder de cómputo para entrenar.

## Conclusión

El modelo Seq2Seq con LSTM logró traducir correctamente frases vistas durante 
el entrenamiento, pero al ampliar el dataset de 50 a 70 frases y probarlo con 
las 20 frases nuevas, solo acertó el 30% (6 de 20), con errores que no fueron 
aproximaciones sino traducciones completamente ajenas al significado original.

Esto confirma que el modelo memoriza patrones específicos en lugar de 
comprender el idioma ruso: al enfrentarse a combinaciones de palabras que no 
vio exactamente igual durante el entrenamiento, falla por completo en vez de 
generalizar.

Este resultado evidencia las limitaciones de las arquitecturas RNN/LSTM 
frente a los Transformers, que usan mecanismos de atención y se entrenan con 
datasets masivos. Para acercarse a un traductor real, este enfoque necesitaría 
muchos más datos, atención entre palabras y mayor capacidad de cómputo.

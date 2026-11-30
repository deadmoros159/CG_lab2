# КГ, лабораторная №2 — вариант 5 (сфера), оценка 3

Базовое задание: UV-сфера, перспективная камера (позиция, yaw/pitch/roll, FOV), один направленный источник, Блинн-Фонг во фрагментном шейдере. В ImGui меняются камера, свет, ambient и материал (альбедо, цвет блика, степень блика).

Запускать из корня `vulkan-starter-app`

```bat
cd C:\Users\ewqazxcds\Desktop\CG_lab2\vulkan-starter-app
.\build-debug\vulkan-starter-app.exe
```

Пересборка:

```bat
cd C:\Users\ewqazxcds\Desktop\CG_lab2
copy /Y lab2\application.cpp vulkan-starter-app\source\application.cpp
copy /Y lab2\shader.vert vulkan-starter-app\shaders\shader.vert
copy /Y lab2\shader.frag vulkan-starter-app\shaders\shader.frag
cd vulkan-starter-app
cmake --build build-debug --parallel
```

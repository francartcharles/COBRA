cmake_minimum_required(VERSION 3.18)
cmake_policy(SET CMP0057 NEW)   # IN_LIST
project(cobra LANGUAGES Fortran)

option(COBRA_OPENMP "Parallelisation OpenMP" ON)
set(COBRA_VUMAT_FLAGS "" CACHE STRING "Options de compilation supplementaires pour la VUMAT (liste separee par ;)")
option(COBRA_VUMAT_HEAP "VUMAT : tableaux locaux sur le tas (/heap-arrays, ancien comportement) au lieu de la pile" OFF)
option(COBRA_VUMAT_SAVE "VUMAT : variables locales persistantes entre appels (SAVE implicite) et initialisees a 0" OFF)
set(COBRA_VUMAT_SAVE_FILES "" CACHE STRING "VUMAT : fichiers (parmi COBRA_VUMAT) compiles avec variables locales persistantes")
option(COBRA_VUMAT_DEBUG "VUMAT : compilation de diagnostic (sans optimisation, informations de ligne, controle des indices)" OFF)
set(COBRA_VUMAT "" CACHE FILEPATH "Fichier(s) VUMAT (.for/.f/.f90) a lier au solveur ; vide = aucune")
set(COBRA_VUMAT_DISPATCH "" CACHE FILEPATH "Aiguillage genere pour plusieurs fichiers VUMAT (vide : un seul fichier, sous-programme vumat)")
set(COBRA_VUMAT_INCLUDES "" CACHE STRING "Dossiers d'include supplementaires des VUMAT (liste separee par ;)")
option(COBRA_NATIVE "Optimiser pour le processeur de la machine (-march=native / -xHost)" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/mod)
# stale compiled modules left in src/ are found before those of mod/ ("not a component name" errors)
file(GLOB _stale_mods ${CMAKE_SOURCE_DIR}/src/*.mod ${CMAKE_SOURCE_DIR}/src/*.smod)
if(_stale_mods)
  message(STATUS "Removing stale Fortran modules in src/: ${_stale_mods}")
  file(REMOVE ${_stale_mods})
endif()

# --- Compiler options per compiler -----------------------------------------
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  set(CMAKE_Fortran_FLAGS_RELEASE "-O3 -funroll-loops")
  set(CMAKE_Fortran_FLAGS_DEBUG   "-O0 -g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -Wall -Wno-unused-dummy-argument")
  if(COBRA_NATIVE)
    string(APPEND CMAKE_Fortran_FLAGS_RELEASE " -march=native")
  endif()
elseif(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")   # ifx (IntelLLVM) or ifort
  # Temporary and automatic arrays larger than 64 KB go on the heap: otherwise ifx puts them on
  # the stack (1 MB on Windows) and large models crash ("stack overflow").
  if(WIN32)
    string(APPEND CMAKE_Fortran_FLAGS " /heap-arrays:64")
  else()
    string(APPEND CMAKE_Fortran_FLAGS " -heap-arrays 64")
  endif()
  if(WIN32)
    set(CMAKE_Fortran_FLAGS_RELEASE "/O3")
    set(CMAKE_Fortran_FLAGS_DEBUG   "/Od /debug:full /check:all /traceback /fpe:0")
    if(COBRA_NATIVE)
      string(APPEND CMAKE_Fortran_FLAGS_RELEASE " /QxHost")
    endif()
  else()
    set(CMAKE_Fortran_FLAGS_RELEASE "-O3")
    set(CMAKE_Fortran_FLAGS_DEBUG   "-O0 -g -check all -traceback -fpe0")
    if(COBRA_NATIVE)
      string(APPEND CMAKE_Fortran_FLAGS_RELEASE " -xHost")
    endif()
  endif()
endif()

# --- Solver library ---------------------------------------------------------
add_library(cobra_core STATIC
  src/cobra_kinds.f90
  src/cobra_mat_elastic.f90
  src/cobra_mat_eos.f90
  src/cobra_mat_plastic.f90
  src/cobra_mat_thermal.f90
  src/cobra_material.f90
  src/cobra_contact.f90
  src/cobra_cohesive.f90
  src/cobra_loads.f90
  src/cobra_model.f90
  src/cobra_vumat.f90
  src/cobra_erosion.f90
  src/cobra_kinematics.f90
  src/cobra_hex8r.f90
  src/cobra_hex8.f90
  src/cobra_tet4.f90
  src/cobra_el2d.f90
  src/cobra_sph.f90
  src/cobra_pcontact.f90
  src/cobra_phasefield.f90
  src/cobra_interaction.f90
  src/cobra_io.f90
  src/cobra_remesh.f90
  src/cobra_restart.f90
  src/cobra_solver.f90
)

if(COBRA_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS Fortran)
  target_link_libraries(cobra_core PUBLIC OpenMP::OpenMP_Fortran)
endif()

# --- User VUMAT (otherwise: empty subroutine reporting that no VUMAT is present) ---
if(COBRA_VUMAT)
  set(_vumat_src ${COBRA_VUMAT})
  # fixed-form sources: lines up to 132 columns, include 'vaba_param.inc'
  foreach(_f ${_vumat_src})
    set(_save OFF)
    if(COBRA_VUMAT_SAVE OR (_f IN_LIST COBRA_VUMAT_SAVE_FILES))
      set(_save ON)
    endif()
    get_filename_component(_ext "${_f}" EXT)
    string(TOLOWER "${_ext}" _ext)
    if(_ext STREQUAL ".for" OR _ext STREQUAL ".f" OR _ext STREQUAL ".f77")
      set_source_files_properties(${_f} PROPERTIES Fortran_FORMAT FIXED)
      if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
        set(_o "-ffixed-line-length-132;-std=legacy;-w")
        if(_save)
          list(APPEND _o "-fno-automatic;-finit-local-zero")
        endif()
        set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "${_o}")
      elseif(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
        # VUMAT: local arrays (nblock) on the stack, as intended by their authors. With
        # /heap-arrays (global options), ifx allocates them on the heap at EVERY call, which serialises
        # the threads (allocator lock) and slows the computation down considerably.
        if(WIN32)
          set(_o "/extend-source:132")
          if(NOT COBRA_VUMAT_HEAP)
            list(APPEND _o "/heap-arrays-")
          endif()
          if(_save)
            list(APPEND _o "/Qsave;/Qinit:zero")
          endif()
          set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "${_o}")
        else()
          set(_o "-extend-source;132")
          if(NOT COBRA_VUMAT_HEAP)
            list(APPEND _o "-no-heap-arrays")
          endif()
          if(_save)
            list(APPEND _o "-save;-init=zero")
          endif()
          set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "${_o}")
        endif()
      endif()
    endif()
  endforeach()
  if(COBRA_VUMAT_DEBUG)
    # diagnostics: source line in the traceback on an invalid operation (trapped by the bridge around the
    # calls) or an out-of-bounds index (stateNew(k, n) with n > NSTATEV...)
    if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
      set(_dbg "-O0;-g;-fbacktrace;-fcheck=bounds")
    elseif(WIN32)
      set(_dbg "/Od;/Zi;/traceback;/check:bounds")
    else()
      set(_dbg "-O0;-g;-traceback;-check;bounds")
    endif()
    foreach(_f ${_vumat_src})
      get_source_file_property(_cur ${_f} COMPILE_OPTIONS)
      if(NOT _cur)
        set(_cur "")
      endif()
      list(APPEND _cur ${_dbg})
      set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "${_cur}")
    endforeach()
    if(WIN32 AND CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
      set_source_files_properties(src/main.f90 PROPERTIES COMPILE_OPTIONS "/traceback")
    endif()
  endif()
  if(COBRA_VUMAT_FLAGS)
    foreach(_f ${_vumat_src})
      get_source_file_property(_cur ${_f} COMPILE_OPTIONS)
      if(NOT _cur)
        set(_cur "")
      endif()
      list(APPEND _cur ${COBRA_VUMAT_FLAGS})
      set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "${_cur}")
    endforeach()
  endif()
  if(COBRA_VUMAT_FLAGS)
    # diagnostic options (/fpe:0, -ffpe-trap...): only effective if the MAIN PROGRAM is compiled with them
    set_source_files_properties(src/main.f90 PROPERTIES COMPILE_OPTIONS "${COBRA_VUMAT_FLAGS}")
  endif()
  message(STATUS "VUMAT : ${_vumat_src}  options : ${COBRA_VUMAT_FLAGS}")
  if(COBRA_VUMAT_DISPATCH)
    list(APPEND _vumat_src ${COBRA_VUMAT_DISPATCH})
  else()
    list(APPEND _vumat_src src/vumat/vumat_dispatch1.f90)
  endif()
  # phase field: user degradation (vudegrade), dispatch generated by the GUI
  if(EXISTS ${CMAKE_BINARY_DIR}/vudegrade_dispatch.f90)
    list(APPEND _vumat_src ${CMAKE_BINARY_DIR}/vudegrade_dispatch.f90)
  else()
    list(APPEND _vumat_src src/vumat/vudegrade_stub.f90)
  endif()
else()
  set(_vumat_src src/vumat/vumat_stub.f90)
endif()

add_executable(cobra src/main.f90 ${_vumat_src})
target_include_directories(cobra PRIVATE ${CMAKE_SOURCE_DIR}/src/vumat ${COBRA_VUMAT_INCLUDES})
target_link_libraries(cobra PRIVATE cobra_core)
if(WIN32 AND CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
  # main thread stack: 256 MB (1 MB by default on Windows); it also runs its share of the
  # VUMAT calls, whose local arrays are on the stack (other threads: OMP_STACKSIZE)
  target_link_options(cobra PRIVATE /F268435456)
endif()

# --- Meshing kernels called from Python (ctypes): shared library --------------
# (cobra_meshlib.dll on Windows, libcobra_meshlib.so on Linux; numpy fallback if absent)
add_library(cobra_meshlib SHARED src/meshlib/cobra_meshlib.f90)
set_target_properties(cobra_meshlib PROPERTIES Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/mod_meshlib)
if(COBRA_OPENMP)
  target_link_libraries(cobra_meshlib PRIVATE OpenMP::OpenMP_Fortran)
endif()
if(WIN32)
  # DLL next to cobra.exe (build/ folder), where Python looks for it
  set_target_properties(cobra_meshlib PROPERTIES PREFIX "" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

# --- Unit tests -------------------------------------------------------------
enable_testing()
add_executable(test_elements tests/test_elements.f90 src/vumat/vumat_stub.f90)
target_link_libraries(test_elements PRIVATE cobra_core)
add_test(NAME elements COMMAND test_elements)

# --- Windows + Intel: runtime DLLs copied next to the executables ------------
# Without this, cobra.exe only starts from the "Intel oneAPI command
# prompt" (libifcoremd.dll, libmmd.dll, libiomp5md.dll... not found).
if(WIN32 AND CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
  get_filename_component(_ifx_bin "${CMAKE_Fortran_COMPILER}" DIRECTORY)
  set(_intel_dlls "")
  foreach(_d libifcoremd libifportmd libmmd libiomp5md svml_dispmd libirngmd libdecimal)
    foreach(_dir "${_ifx_bin}"
                 "${_ifx_bin}/../redist/intel64_win/compiler"
                 "${_ifx_bin}/../../redist/intel64_win/compiler")
      if(EXISTS "${_dir}/${_d}.dll")
        list(APPEND _intel_dlls "${_dir}/${_d}.dll")
        break()
      endif()
    endforeach()
  endforeach()
  if(_intel_dlls)
    message(STATUS "DLL Intel copiees a cote des executables : ${_intel_dlls}")
    foreach(_t cobra test_elements cobra_meshlib)
      add_custom_command(TARGET ${_t} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_intel_dlls} $<TARGET_FILE_DIR:${_t}>)
    endforeach()
  else()
    message(WARNING "DLL d'execution Intel non trouvees pres de ${_ifx_bin} : "
                    "lancer Cobra depuis l'invite oneAPI ou ajouter ce dossier au PATH.")
  endif()
endif()

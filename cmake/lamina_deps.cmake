# The sources the build downloads into third_party/ (outside git), each at a pinned commit and checked by its SHA-256:
#
#   lamina_ggml(<var>)       <var>: third_party/ggml-src, ggml (github.com/ggml-org/ggml): the CPU experts, ggml-cuda's
#                            MMQ kernels for the prompt path, the image encoder's CPU path, gguf, the type traits.  The
#                            commit's src/, include/, cmake/ and CMakeLists.txt are llama.cpp v1.1.1's ggml/, byte for byte.
#   lamina_llama_ref(<var>)  <var>: third_party/llama.cpp-ref, the llama.cpp files the tests compare against: its
#                            pre-tokenizer (src/unicode.cpp, pretokenize_parity) and a Qwen vocabulary with its reference
#                            vectors (tools/test_lamina_tokenizer.py); "" when they cannot be downloaded (the tests that
#                            need them are left out or skip).
#
# A folder is used when its .lamina-commit names the pinned commit; one an earlier pin left (another commit in that file)
# is replaced, one without that file (not this build's download) is refused.  The libraries small enough for git are
# in third_party/ as released (cpp-httplib, nlohmann-json, stb, gguf-py: each folder's VERSION.txt).
set(LAMINA_GGML_COMMIT 4b326040f9303c302abf1ab9703261be2286b167)   # ggml 1.2.0 = llama.cpp v1.1.1's ggml/
set(LAMINA_GGML_SHA256 d951e187631d0aaab7990326358286bdd45a0ff67c481abb2ecb47795f40a505)
set(LAMINA_LLAMA_REF_COMMIT 1579b02545274244eb159d204218d8dfab37baf0)   # llama.cpp v1.1.1
set(LAMINA_LLAMA_REF_FILES
    LICENSE                           94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d
    src/unicode.cpp                   010905b38314d2b14d2708cf295902363fc4668be8d05dc11dcd99e48ca19b74
    src/unicode.h                     6ab1443893fc6fda3bf6728e45abc75c710eeaaefd1b0fc5bd9ea45e6f95e36e
    src/unicode-data.cpp              83e7563f59fd92b6a08e09bff60dca3a4909e291a23ad88e06e867990c04e7ee
    src/unicode-data.h                370697e8379a9712acd423759c076972fa5f3ec690133a9c295cd87f39c63fd1
    models/ggml-vocab-qwen35.gguf     63ed952ff338996cf0bdf24a7b10015124273f75c6dc9bb427356aa3f67ec62c
    models/ggml-vocab-qwen35.gguf.inp 0fc6547e7876cd5b2ef64a9d319c6e39040eb53986660bd4227ed7ddef017a94
    models/ggml-vocab-qwen35.gguf.out 5efe225820325303857d0a087a8d59216f0d1e9a9e31133e7a5b44c3c4e1e9ca)

# <url> into <file>, three tries, its SHA-256 checked; <ok>: TRUE, or the last failure's reason
function(_lamina_download url file sha ok)
  foreach(_try 1 2 3)
    file(DOWNLOAD "${url}" "${file}" STATUS _st TLS_VERIFY ON INACTIVITY_TIMEOUT 60)
    list(GET _st 0 _code)
    if(_code EQUAL 0)
      file(SHA256 "${file}" _sha)
      if(_sha STREQUAL sha)
        set(${ok} TRUE PARENT_SCOPE)
        return()
      endif()
      set(_st "1;its SHA-256 is ${_sha}, not ${sha}")
    endif()
    file(REMOVE "${file}")
    list(GET _st 1 _why)
    if(_try LESS 3)
      message(STATUS "${url}: the download failed (${_why}); trying again")
    endif()
  endforeach()
  set(${ok} "${_why}" PARENT_SCOPE)
endfunction()

# the commit <dir>/.lamina-commit names ("" without one)
function(_lamina_marked dir out)
  set(_v "")
  if(EXISTS "${dir}/.lamina-commit")
    file(STRINGS "${dir}/.lamina-commit" _v LIMIT_COUNT 1)
  endif()
  set(${out} "${_v}" PARENT_SCOPE)
endfunction()

# <dir> may be (re)written: TRUE when it is missing or this build's download of another commit, else a fatal error
function(_lamina_replaceable dir what)
  _lamina_marked("${dir}" _have)
  if(EXISTS "${dir}" AND _have STREQUAL "")
    message(FATAL_ERROR "${dir} holds a ${what} this build did not download (no .lamina-commit in it). Move it away"
                        "${ARGN}.")
  elseif(EXISTS "${dir}")
    message(STATUS "${what}: replacing ${_have} in ${dir}")
    file(REMOVE_RECURSE "${dir}")
  endif()
endfunction()

function(lamina_ggml out)
  get_filename_component(_tp "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../third_party" ABSOLUTE)
  set(_dir "${_tp}/ggml-src")
  set(${out} "${_dir}" PARENT_SCOPE)
  # the llama.cpp folder of the builds before this one: its ggml came from there (its .lamina-commit marks it as theirs)
  _lamina_marked("${_tp}/llama.cpp" _old)
  if(NOT _old STREQUAL "")
    message(STATUS "ggml: removing ${_tp}/llama.cpp, an earlier build's download")
    file(REMOVE_RECURSE "${_tp}/llama.cpp")
  endif()
  _lamina_marked("${_dir}" _have)
  if(_have STREQUAL LAMINA_GGML_COMMIT)
    return()
  endif()
  # one configure at a time unpacks it (two build folders configured at once share the folder)
  file(LOCK "${_tp}/ggml-src.lock" GUARD FUNCTION TIMEOUT 1800)
  _lamina_marked("${_dir}" _have)
  if(_have STREQUAL LAMINA_GGML_COMMIT)
    return()
  endif()
  _lamina_replaceable("${_dir}" ggml ", or name a ggml tree with -DLAMINA_GGML_DIR=<folder>")
  string(SUBSTRING "${LAMINA_GGML_COMMIT}" 0 8 _short)
  set(_zip "${_tp}/ggml-src-${_short}.zip")
  set(_url "https://github.com/ggml-org/ggml/archive/${LAMINA_GGML_COMMIT}.zip")
  message(STATUS "ggml ${_short}: downloading ${_url}")
  _lamina_download("${_url}" "${_zip}" ${LAMINA_GGML_SHA256} _ok)
  if(NOT _ok STREQUAL TRUE)
    message(FATAL_ERROR "ggml ${_short}: the download failed (${_ok}). Configure again, or put a copy of that commit in "
                        "${_dir} with a .lamina-commit file holding ${LAMINA_GGML_COMMIT}.")
  endif()
  set(_tmp "${_tp}/ggml-src.unpack")
  file(REMOVE_RECURSE "${_tmp}")
  file(ARCHIVE_EXTRACT INPUT "${_zip}" DESTINATION "${_tmp}")
  file(GLOB _top LIST_DIRECTORIES true "${_tmp}/*")
  list(LENGTH _top _n)
  if(NOT _n EQUAL 1)
    message(FATAL_ERROR "ggml ${_short}: ${_zip} does not hold one folder")
  endif()
  foreach(_try 1 2 3 4 5)   # an antivirus scanner can still hold a file of the fresh unpack
    file(RENAME "${_top}" "${_dir}" RESULT _r)
    if(_r EQUAL 0)
      break()
    elseif(_try EQUAL 5)
      message(FATAL_ERROR "ggml ${_short}: ${_top} cannot be moved to ${_dir}: ${_r}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 2)
  endforeach()
  file(REMOVE_RECURSE "${_tmp}")
  file(REMOVE "${_zip}")
  file(WRITE "${_dir}/.lamina-commit" "${LAMINA_GGML_COMMIT}\n")
  message(STATUS "ggml ${_short}: ${_dir}")
endfunction()

function(lamina_llama_ref out)
  get_filename_component(_tp "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../third_party" ABSOLUTE)
  set(_dir "${_tp}/llama.cpp-ref")
  set(${out} "${_dir}" PARENT_SCOPE)
  _lamina_marked("${_dir}" _have)
  if(_have STREQUAL LAMINA_LLAMA_REF_COMMIT)
    return()
  endif()
  file(LOCK "${_tp}/llama.cpp-ref.lock" GUARD FUNCTION TIMEOUT 1800)
  _lamina_marked("${_dir}" _have)
  if(_have STREQUAL LAMINA_LLAMA_REF_COMMIT)
    return()
  endif()
  _lamina_replaceable("${_dir}" "llama.cpp reference")
  string(SUBSTRING "${LAMINA_LLAMA_REF_COMMIT}" 0 8 _short)
  file(REMOVE_RECURSE "${_dir}.part")
  set(_files ${LAMINA_LLAMA_REF_FILES})
  while(_files)
    list(POP_FRONT _files _f _sha)
    _lamina_download("https://raw.githubusercontent.com/ggml-org/llama.cpp/${LAMINA_LLAMA_REF_COMMIT}/${_f}"
                     "${_dir}.part/${_f}" ${_sha} _ok)
    if(NOT _ok STREQUAL TRUE)
      message(STATUS "llama.cpp ${_short}: ${_f} could not be downloaded (${_ok}): the tests that compare against it "
                     "are left out")
      file(REMOVE_RECURSE "${_dir}.part")
      set(${out} "" PARENT_SCOPE)
      return()
    endif()
  endwhile()
  file(RENAME "${_dir}.part" "${_dir}")
  file(WRITE "${_dir}/.lamina-commit" "${LAMINA_LLAMA_REF_COMMIT}\n")
  message(STATUS "llama.cpp ${_short}: the tests' reference files in ${_dir}")
endfunction()

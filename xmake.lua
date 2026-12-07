set_languages("c++20")
set_version("1.6.16")

-- Termux/Android: xmake may resolve system fmt/spdlog/abseil whose include
-- dir is $PREFIX/include. Added as `-isystem`, that dir shadows libc++'s
-- C wrappers (<string.h>, <math.h>, ...). Treat external package headers as
-- normal `-I` so the compiler keeps its own libc++ search order.
if os.getenv("PREFIX") then
    set_policy("package.include_external_headers", false)
end

-- MSVC has no gcov runtime, so only add the coverage mode where it can work.
if is_plat("windows") then
    add_rules("mode.debug", "mode.release")
else
    add_rules("mode.debug", "mode.release", "mode.coverage")
end

-- Dependencies (xmake installs a package only when a built target references it)
add_requires("doctest", "fmt", "nanobench", "spdlog")
add_requires("cxxopts", {optional = true})

-- ---------------------------------------------------------------------------
-- Options (mirror the CMake configuration)
-- ---------------------------------------------------------------------------
option("tests")
    set_default(true)
    set_showmenu(true)
    set_description("Build the doctest suite")

option("benchmarks")
    set_default(false)
    set_showmenu(true)
    set_description("Build the nanobench micro-benchmarks")

option("standalone")
    set_default(true)
    set_showmenu(true)
    set_description("Build the standalone example")

option("docs")
    set_default(false)
    set_showmenu(true)
    set_description("Generate Doxygen documentation")

option("native")
    set_default(false)
    set_showmenu(true)
    set_description("Tune release builds for the host CPU")

-- Coverage is gcov-based (GCC/Clang). MSVC has no gcov runtime, so warn instead
-- of silently pretending the build is instrumented.
if is_mode("coverage") and is_plat("windows") then
    print("warning: coverage mode requires GCC/Clang (gcov); MSVC builds will not be instrumented")
end

add_includedirs("include")

-- ---------------------------------------------------------------------------
-- Per-target warning policy (kept in target scope so it actually applies)
-- ---------------------------------------------------------------------------
function enable_warnings()
    if is_plat("windows") then
        set_warnings("all", "extra", "error")
        add_cxflags("/utf-8", {force = true})
        add_cxflags("/wd4702", {force = true})
        add_cxflags("/wd4819", {force = true})
        if is_mode("release") and has_config("native") then
            add_cxflags("/arch:AVX2", {force = true})
        end
    else
        set_warnings("all", "error")
        -- Termux/Android ships its libc++ headers under $PREFIX
        local prefix = os.getenv("PREFIX")
        if prefix then
            add_cxflags("-Wno-unused-command-line-argument", {force = true})
            add_sysincludedirs(prefix .. "/include/c++/v1", {public = true})
        end
        -- Host-native tuning is opt-in: it makes binaries non-portable and builds
        -- non-reproducible, so it is off by default.
        if is_mode("release") and has_config("native") then
            add_cxflags("-march=native", {force = true})
            add_cxflags("-mtune=native", {force = true})
        end
    end
end

-- ---------------------------------------------------------------------------
-- Library targets
-- ---------------------------------------------------------------------------

-- dependency-free cutting-plane framework (Strategy-pattern Context)
target("EllAlgoCore")
    set_kind("headeronly")
    add_headerfiles("include/(ellalgo/**.hpp)")
    add_includedirs("include", {public = true})
    add_rules("utils.install.cmake_importfiles")

target("EllAlgo")
    set_kind("static")
    add_deps("EllAlgoCore")
    add_files("source/*.cpp")
    add_packages("fmt", "spdlog")
    add_headerfiles("include/(ellalgo/**.hpp)")
    add_includedirs("include", {public = true})
    add_rules("utils.install.cmake_importfiles")
    enable_warnings()

-- ---------------------------------------------------------------------------
-- Tests
-- ---------------------------------------------------------------------------
if has_config("tests") then
    target("test_ellalgo")
        set_kind("binary")
        add_deps("EllAlgo")
        add_files("test/source/*.cpp")
        add_packages("doctest", "fmt", "spdlog")
        add_tests("default")
        enable_warnings()
end

-- ---------------------------------------------------------------------------
-- Benchmarks: one target per bench/BM_*.cpp, matching the CMake glob
-- ---------------------------------------------------------------------------
if has_config("benchmarks") then
    for _, bench_file in ipairs(os.files("bench/BM_*.cpp")) do
        local bench_name = path.basename(bench_file)
        target(bench_name)
            set_kind("binary")
            add_deps("EllAlgo")
            add_files(bench_file)
            add_packages("nanobench", "fmt", "spdlog")
            enable_warnings()
    end
end

-- ---------------------------------------------------------------------------
-- Standalone executable
-- ---------------------------------------------------------------------------
if has_config("standalone") then
    target("EllAlgoStandalone")
        set_kind("binary")
        add_deps("EllAlgo")
        add_files("standalone/source/main.cpp")
        add_packages("cxxopts", "spdlog")
        -- set_basename keeps the platform extension (.exe on Windows)
        set_basename("EllAlgo")
        enable_warnings()
end

-- ---------------------------------------------------------------------------
-- Header self-containment check: compile every public header in its own TU
-- ---------------------------------------------------------------------------
target("header_check")
    set_kind("object")
    set_default(false)
    add_includedirs("include")
    enable_warnings()
    on_load(function (target)
        local dir = path.join(target:autogendir(), "headers")
        os.mkdir(dir)
        for _, header in ipairs(os.files("include/ellalgo/**.hpp")) do
            local rel = path.relative(header, "include")
            local src = path.join(dir, rel:gsub("[/\\]", "_") .. ".cpp")
            io.writefile(src, format('#include "%s"\n', rel:gsub("\\", "/")))
            target:add("files", src)
        end
    end)

-- ---------------------------------------------------------------------------
-- Doxygen documentation
-- ---------------------------------------------------------------------------
if has_config("docs") then
    target("docs")
        set_kind("phony")
        on_run(function ()
            local find_program = import("lib.detect.find_program")
            local doxygen = find_program("doxygen")
            if not doxygen then
                print("warning: doxygen not found; install it to generate documentation")
                return
            end
            local project_dir = os.projectdir()
            local out_dir = path.join(project_dir, "build", "doxygen")
            os.mkdir(out_dir)
            local doxyfile = io.readfile(path.join(project_dir, "documentation", "Doxyfile"))
            doxyfile = doxyfile:gsub("@DOXYGEN_PROJECT_NAME@", "EllAlgo")
            doxyfile = doxyfile:gsub("@DOXYGEN_PROJECT_VERSION@", "1.6.16")
            doxyfile = doxyfile:gsub("@DOXYGEN_PROJECT_ROOT@", project_dir)
            doxyfile = doxyfile:gsub("@DOXYGEN_OUTPUT_DIRECTORY@", out_dir)
            local generated = path.join(out_dir, "Doxyfile")
            io.writefile(generated, doxyfile)
            os.cp(path.join(project_dir, "ellalgo.svg"), out_dir)
            os.execv(doxygen, {generated})
        end)
end

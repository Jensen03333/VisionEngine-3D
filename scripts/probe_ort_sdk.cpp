// Optional Windows environment check. This executable does not load a model.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <array>
#include <filesystem>
#include <iostream>

int main() {
    std::array<wchar_t, 32768> path{};
    const auto module = GetModuleHandleW(L"onnxruntime.dll");
    if (!module) {
        return 1;
    }
    const auto size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (size == 0 || size == path.size()) {
        return 1;
    }
    const auto* base = OrtGetApiBase();
    std::cout << "loaded_dll=" << std::filesystem::path(path.data()).u8string()
              << "\nnative_ort_version=" << base->GetVersionString()
              << " header_API=" << ORT_API_VERSION << std::endl;
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) {
        std::cerr << "Header and loaded DLL have incompatible API versions\n";
        return 2;
    }
    Ort::InitApi(api);
    for (const auto& provider : Ort::GetAvailableProviders()) {
        std::cout << "provider=" << provider << '\n';
    }
}

#include "engine.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/weights/source/metadata.h"
#include "engine/io/path.h"
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        std::filesystem::path assets, weights;
        bool fused = true, stream = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: tyloinfer-d1-native --assets <HF-directory> [--weights <HF-directory-or-GGUF>]"
                             " [--weights-placement stream|vram] [--unfused]\n";
                return 0;
            }
            if (arg == "--unfused")
                fused = false;
            else if (arg == "--weights-placement" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "stream" && value != "vram")
                    throw std::invalid_argument("weights placement must be stream or vram");
                stream = value == "stream";
            } else if ((arg == "--assets" || arg == "--weights") && i + 1 < argc) {
                auto value = tyloi::path_from_utf8(argv[++i]);
                if (arg == "--assets")
                    assets = std::move(value);
                else
                    weights = std::move(value);
            } else
                throw std::invalid_argument("usage: tyloinfer-d1-native --assets <HF-directory> [--weights "
                                            "<HF-directory-or-GGUF>] [--weights-placement stream|vram] [--unfused]");
        }
        if (assets.empty())
            throw std::invalid_argument("d1 native requires local configuration assets");
        if (weights.empty())
            weights = assets;
        tyloi::cuda::Executor executor({}, 0);
        auto scope = executor.enter();
        tyloi::models::lfm3::d1::Input input(assets, weights);
        tyloi::models::lfm3::d1::Engine engine(input, fused, stream);
        std::cout << engine.ready().dump() << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                std::cout << engine.evaluate(tyloi::models::lfm3::d1::Request::parse(line)).dump() << std::endl;
                engine.release();
            } catch (const std::exception& error) {
                std::cout << tyloi::Metadata{{"error", error.what()}}.dump() << std::endl;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "d1-native: " << error.what() << std::endl;
        return 2;
    }
}

#include "benchmark_scene.hpp"
#include "pcl_icp.hpp"
#include "pose_report.hpp"
#include "vision_engine/pointcloud/pipeline.hpp"
#include <iomanip>
#include <iostream>
#include <map>

namespace ve = vision_engine;
namespace vp = ve::pose;
namespace fs = std::filesystem;
namespace {
struct Timed {
    vp::Registration result;
    double ms{};
};
template<class Function> Timed measure(Function call) {
    ve::ScopedProfiler::Microseconds elapsed{};
    vp::Registration result;
    {
        const ve::ScopedProfiler timer(elapsed);
        result = call();
    }
    return {std::move(result), elapsed.count()/1000};
}

struct Prepared {
    ve::ObjectModel object;
    ve::Mesh mesh;
    ve::Cloud surface;
    std::unique_ptr<vp::FpfhRansacEstimator> fpfh;
    std::unique_ptr<vp::PpfEstimator> ppf;
    ve::ScopedProfiler::Microseconds fpfh_time{}, ppf_time{};

    Prepared(const fs::path& dataset, const ve::ObjectModel& entry, const vp::PoseOptions& o)
        : object(entry), mesh(ve::read_mesh(dataset / entry.cad_path, entry.scale_to_m)),
          surface(vp::sample_surface(mesh,o.surface_samples,o.coarse.seed)) {
        {
            const ve::ScopedProfiler timer(fpfh_time);
            fpfh = std::make_unique<vp::FpfhRansacEstimator>(surface,o.coarse);
        }
        const ve::ScopedProfiler timer(ppf_time);
        ppf = std::make_unique<vp::PpfEstimator>(surface,o.ppf);
    }
};

class Comparison {
  public:
    Comparison(const fs::path& dataset, const fs::path& config)
        : dataset_(dataset), options_(vp::load_pose_options(config/"pipeline_config.yaml")),
          point_(options_.fine), robust_(options_.fine) {
        for (auto& entry : ve::load_objects(config/"objects_meta.yaml"))
            catalog_.emplace(entry.id,std::move(entry));
    }

    void real(const fs::path& scene_path, const ve::CloudOptions& options) {
        ve::BopGrabber reader(scene_path);
        for (auto id : reader.frame_ids()) {
            const auto frame = reader.read(id);
            const auto scene = ve::process_scene(*frame, options);
            const auto annotations = reader.annotations(id);
            for (std::size_t i=0; i<annotations.size(); ++i) {
                const auto& a = annotations[i];
                const auto instance = ve::process_instance(*frame, scene.depth, reader.visible_mask(*frame,i), options);
                const auto& m = model(a.object_id);
                vp::Pose truth = vp::Pose::Identity();
                truth.linear() = Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(a.camera_from_object.rotation.data());
                truth.translation() = benchmark_scene::eigen(a.camera_from_object.translation_m);
                std::cout << "{\"kind\":\"real\",\"frame\":" << id << ",\"gt_index\":" << i << ",\"visible_fraction\":";
                pose_report::number(std::cout,a.visible_fraction);
                evaluate(m, instance.cloud, truth, {});
            }
        }
    }

    void controlled() {
        const auto& m = model(22);
        for (unsigned seed : {37u,811u,2027u}) {
            const double phase = static_cast<double>(seed%11);
            const auto truth = benchmark_scene::rigid({.31+.03*phase,-.49,.7}, .57+.09*phase, {.06,-.034,.71});
            const auto initial = truth * benchmark_scene::rigid({-.3,.63,.31+.02*phase}, .12, {.003,-.002,.002});
            const auto sample = vp::sample_surface(m.mesh,options_.surface_samples,seed);
            for (unsigned cut : {0u, 35u, 60u}) {
                for (double noise : {0., .35, .8}) {
                    const auto c = benchmark_scene::observation(sample,truth,seed,cut,noise);
                    std::cout << "{\"kind\":\"controlled\",\"seed\":" << seed << ",\"cut_percent\":" << cut
                              << ",\"noise_z_mm\":" << noise << ",\"visible\":" << c.visible << ",\"clutter\":" << c.clutter;
                    evaluate(m,c.scene,truth,initial);
                }
            }
        }
    }
  private:
    const Prepared& model(int id) {
        return models_.try_emplace(id,dataset_,catalog_.at(id),options_).first->second;
    }

    void report(const Timed& timed, const Prepared& m, const vp::Pose& truth) const {
        std::optional<vp::PoseError> error;
        if (timed.result.camera_from_object)
            error = vp::evaluate_pose(m.object,m.mesh,*timed.result.camera_from_object,truth);
        pose_report::registration(std::cout,timed.result,timed.ms,error);
    }

    void refiners(const Prepared& m, const ve::Cloud& scene, const vp::Pose& initial, const vp::Pose& truth) const {
        std::cout << "{\"point\":";
        report(measure([&]{return point_.refine(m.surface,scene,initial);}), m, truth);
        std::optional<vp::Pose> native_at_limit;
        auto pcl = measure([&]{return benchmark_pcl::refine(m.surface,scene,initial,options_.fine,&native_at_limit);});
        std::cout << ",\"pcl_strict\":";
        report(pcl,m,truth);
        // Official hasConverged() also accepts ITERATIONS. Expose both readings of the same align() call.
        if (native_at_limit) {
            pcl.result.camera_from_object = *native_at_limit;
            pcl.result.status = vp::Status::converged;
        }
        std::cout << ",\"pcl\":";
        report(pcl,m,truth);
        std::cout << ",\"robust\":";
        report(measure([&]{return robust_.refine(m.surface,scene,initial);}), m, truth);
        std::cout << '}';
    }

    void engine(const vp::IPoseEstimator& estimator, const Prepared& m, const ve::Cloud& scene,
                const vp::Pose& truth) const {
        const auto coarse = measure([&]{return estimator.estimate(scene);});
        std::cout << "{\"coarse\":";
        report(coarse,m,truth);
        std::cout << ",\"fine\":";
        if (coarse.result.camera_from_object) refiners(m,scene,*coarse.result.camera_from_object,truth);
        else std::cout << "null";
        std::cout << '}';
    }

    void evaluate(const Prepared& m, const ve::Cloud& scene, const vp::Pose& truth,
                  const std::optional<vp::Pose>& initial) const {
        std::cout << ",\"object_id\":" << m.object.id << ",\"scene_points\":" << scene.size()
                  << ",\"pcl_version\":\"" << benchmark_pcl::version() << "\",\"indexed_pairs\":" << m.ppf->indexed_pairs()
                  << ",\"fpfh_index_ms\":" << m.fpfh_time.count()/1000 << ",\"ppf_index_ms\":" << m.ppf_time.count()/1000
                  << ",\"truth\":";
        pose_report::matrix(std::cout,truth);
        std::cout << ",\"fpfh\":";
        engine(*m.fpfh,m,scene,truth);
        std::cout << ",\"ppf\":";
        engine(*m.ppf,m,scene,truth);
        if (initial) {
            std::cout << ",\"perturbed_initial\":";
            pose_report::matrix(std::cout,*initial);
            std::cout << ",\"from_perturbation\":";
            refiners(m,scene,*initial,truth);
        }
        std::cout << "}\n";
    }

    fs::path dataset_;
    vp::PoseOptions options_;
    vp::PointToPointIcp point_;
    vp::RobustIcp robust_;
    std::map<int,ve::ObjectModel> catalog_;
    std::map<int,Prepared> models_;
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1])=="--help") {
            std::cout << "run_phase6_comparison [--dataset BOP_ROOT] [--config DIR] [--scene SPLIT/SCENE]\n";
            return 0;
        }
        fs::path dataset="datasets/raw/tless_phase1", config="config", scene="test_primesense/000014";
        for (int i=1; i<argc; ++i) {
            const std::string key=argv[i];
            if (++i==argc) throw std::invalid_argument("Missing value for "+key);
            if (key=="--dataset") dataset=argv[i];
            else if (key=="--config") config=argv[i];
            else if (key=="--scene") scene=argv[i];
            else throw std::invalid_argument("Unknown option: "+key);
        }
        std::cout << std::setprecision(17);
        Comparison comparison(dataset,config);
        comparison.real(dataset/scene,ve::load_options(config/"pipeline_config.yaml"));
        comparison.controlled();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "run_phase6_comparison: " << e.what() << '\n';
        return 1;
    }
}


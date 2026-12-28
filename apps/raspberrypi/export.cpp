// Export complete sample directories. A crash after publishing may repeat samples;
// macOS deduplicates by JPEG SHA-256. Capture can continue during export.
#include <json-c/json.h>
#include <openssl/sha.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

static void command(const fs::path &dir, std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &arg:args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t child=fork();
    if (child<0) throw std::runtime_error("fork failed");
    if (child==0) {
        if (chdir(dir.c_str())==0) execvp(argv.front(),argv.data());
        _exit(127);
    }
    int status;
    while (waitpid(child,&status,0)<0)
        if (errno!=EINTR) throw std::runtime_error("waitpid failed");
    if (!WIFEXITED(status) || WEXITSTATUS(status)!=0) throw std::runtime_error(args.front()+" failed");
}
static std::string digest(const fs::path &path) {
    auto length=fs::file_size(path);
    if (!length || length>(16u<<20)) throw std::runtime_error("Invalid capture image");
    std::vector<unsigned char> data(length);
    std::ifstream input(path,std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(data.data()),length)) throw std::runtime_error("JPEG read failed");
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(data.data(),data.size(),hash);
    std::string out;
    for (auto octet:hash) {
        constexpr char digits[]="0123456789abcdef";
        out+=digits[octet>>4]; out+=digits[octet&15];
    }
    return out;
}
static void pack(const std::vector<fs::path> &samples,const fs::path &output) {
    std::string pattern=(output/".higgs-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("Cannot stage ZIP");
    fs::path temp=pattern;
    try {
        fs::create_directory(temp/"images");
        Json root(json_object_new_object(),json_object_put);
        auto rows=json_object_new_array();
        json_object_object_add(root.get(),"schema",json_object_new_string("higgs.capture/v1"));
        json_object_object_add(root.get(),"samples",rows);
        std::vector<std::string> args={"zip","-q","-0","-X","pack.zip","samples.json"};
        for (auto &dir:samples) {
            auto id=dir.filename().string();
            if (!fs::is_regular_file(fs::symlink_status(dir/"sample.json")) ||
                !fs::is_regular_file(fs::symlink_status(dir/"photo.jpg")))
                throw std::runtime_error("Invalid sample files");
            Json row(json_object_from_file((dir/"sample.json").c_str()),json_object_put);
            json_object *name=nullptr,*sha=nullptr;
            if (!row || !json_object_object_get_ex(row.get(),"id",&name) || !json_object_is_type(name,json_type_string)
                || id!=json_object_get_string(name) || !json_object_object_get_ex(row.get(),"sha256",&sha)
                || !json_object_is_type(sha,json_type_string)) throw std::runtime_error("Invalid capture metadata");
            auto relative="images/"+id+".jpg";
            fs::copy_file(dir/"photo.jpg",temp/relative);
            if (digest(temp/relative)!=json_object_get_string(sha)) throw std::runtime_error("JPEG checksum mismatch");
            json_object_array_add(rows,row.release());
            args.push_back(relative);
        }
        if (json_object_to_file((temp/"samples.json").c_str(),root.get())!=0) throw std::runtime_error("Manifest write failed");
        command(temp,args);
        command(temp,{"unzip","-tqq","pack.zip"});
        auto target=output/("higgs-pi-"+samples.front().filename().string()+".zip");
        // Never overwrite a previously delivered package, including after a partial retry.
        for (int suffix=1;fs::exists(target);++suffix)
            target=output/("higgs-pi-"+samples.front().filename().string()+"-"+std::to_string(suffix)+".zip");
        fs::rename(temp/"pack.zip",target);
        std::cout<<target<<std::endl;
        for (auto &dir:samples) {
            if (dir.parent_path().filename()=="pending")
                fs::rename(dir,dir.parent_path().parent_path()/"exported"/dir.filename());
        }
    } catch (...) { fs::remove_all(temp); throw; }
    fs::remove_all(temp);
}
int main(int argc,char **argv) {
    try {
        bool selected=argc==4 && std::string(argv[3])=="--selected";
        if (argc!=3 && !selected) { std::cerr<<"Usage: higgs-export STORE DESTINATION [--selected]\n"; return 2; }
        fs::path store=argv[1],output=fs::absolute(argv[2]);
        if (!fs::is_directory(store/"pending")) throw std::runtime_error("Missing capture store");
        int lock=open((store/".export.lock").c_str(),O_RDWR|O_CREAT|O_CLOEXEC,0600);
        if (lock<0 || flock(lock,LOCK_EX|LOCK_NB)<0) throw std::runtime_error("Cannot lock capture store for export");
        fs::create_directories(output);
        fs::create_directories(store/"exported");
        std::vector<fs::path> rows;
        const std::regex uuid("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");
        if (selected) {
            // Resolve all IDs under the export lock before publishing the first part.
            std::set<std::string> seen;
            std::string id;
            while (std::getline(std::cin,id)) {
                if (!std::regex_match(id,uuid) || !seen.insert(id).second)
                    throw std::runtime_error("Invalid or duplicate sample ID");
                auto dir=store/"pending"/id;
                if (!fs::exists(dir)) dir=store/"exported"/id;
                if (!fs::is_directory(fs::symlink_status(dir)))
                    throw std::runtime_error("Missing selected sample");
                rows.push_back(dir);
            }
            if (rows.empty() || !std::cin.eof()) throw std::runtime_error("Invalid selection");
        } else {
            for (auto &entry:fs::directory_iterator(store/"pending"))
                if (fs::is_directory(entry.symlink_status()) && std::regex_match(entry.path().filename().string(),uuid))
                    rows.push_back(entry.path());
            std::sort(rows.begin(),rows.end());
        }
        for (size_t i=0;i<rows.size();i+=250) pack({rows.begin()+i,rows.begin()+std::min(i+250,rows.size())},output);
        close(lock);
        return 0;
    } catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
}

set -eu
cd /var/tmp/dream-smoke-1211
fetch_upstream(){
 name=$1
 url=$2
 digest=$3
 mkdir -p dreaming-agent-train/vendor/$name
 curl -fsSL --retry 5 --max-time 240 "$url" -o downloads/$name.tar.gz
 echo "$digest  downloads/$name.tar.gz" | sha256sum -c -
 tar -xzf downloads/$name.tar.gz --strip-components=1 -C dreaming-agent-train/vendor/$name
}
fetch_upstream uni-agent https://codeload.github.com/verl-project/uni-agent/tar.gz/77591814f1412450ed65bfa9c757a2acd576fc08 45e4858ef8f325bd96dcf3c05c56e1ae6c3ecf67929d11621c03c8cb796637e9
fetch_upstream librarian-agents https://codeload.github.com/teresaz05/librarian-agents/tar.gz/27c9d86391b5da9c04e88b920076fa3867782bb9 d6a3c4baad16d90ba45bbbe9974df837f0dbaef46c697506eb90a934a94ca59f
echo UPSTREAM_READY

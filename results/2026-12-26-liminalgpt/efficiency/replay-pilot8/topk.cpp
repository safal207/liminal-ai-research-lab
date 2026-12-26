#include <algorithm>
#include <vector>
#include <utility>
#include <functional>
extern "C" int topk(const float* rows,int m,int n,int k,int* out) {
 if(!rows||!out||m<=0||n<k||k<=0)return -1;
 using P=std::pair<float,int>;
 std::vector<P> heap;heap.reserve(k);
 for(int i=0;i<m;i++){
  const float* p=rows+(size_t)i*n;heap.clear();
  for(int j=0;j<k;j++)heap.emplace_back(p[j],j);
  std::make_heap(heap.begin(),heap.end(),std::greater<P>());
  for(int j=k;j<n;j++){
   if(p[j]>heap.front().first){
    std::pop_heap(heap.begin(),heap.end(),std::greater<P>());
    heap.back()=P(p[j],j);
    std::push_heap(heap.begin(),heap.end(),std::greater<P>());
   }
  }
  for(int j=0;j<k;j++)out[(size_t)i*k+j]=heap[j].second;
 }
 return 0;
}

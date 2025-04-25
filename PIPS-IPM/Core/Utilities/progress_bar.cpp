#include "progress_bar.h"

#include <iostream>
#include <iomanip>

void print_progress_bar(int progress, int total, int width, bool carriage_return) {
   /* Calculate percentage of completion and round it to the bar. */
   double percentage = static_cast<double>(progress) / total;
   int pos = static_cast<int>(percentage * width);

   std::cout << "[";
   for (int i = 0; i < width; ++i) {
      if (i < pos)
         std::cout << "=";
      else if (i == pos)
         std::cout << ">";
      else
         std::cout << " ";
   }

   std::cout << "] " << std::fixed << std::setprecision(1) << (percentage * 100.0) << " %";

   if (progress == total || !carriage_return)
      std::cout << "\n\n";
   else
      std::cout << "\r";

   std::cout.flush();
}

#pragma once

/** Progress bar implementation */

/** Function to display the progress bar. Displays and overwrites a progress bar like
 *
 * [>                             ]  1.0 %
 * [================>             ] 50.0 %
 * [============================> ] 99.0 %
 * [==============================] 100.0 %
 *
 * Width specifies the space between '[' and ']'.
 *
 * Per default, the function uses \r the carriage return to overwrite the last line. So calling this multiple times will overwrite/update the progress bar.
 * If other output is printed inbetween, pass carriage_return false.
 */
void print_progress_bar(int progress, int total, int width, bool carriage_return = true);
// adapted from Ipopt's IpLibraryLoader

#include "LibraryLoader.h"

#include <exception>
#include <sstream>
#include <cstring>
#include <cassert>

#ifdef _WIN32
# include <windows.h>
#else
# include <dlfcn.h>
#endif

#ifdef _WIN32
// add description of last error on windows to string
// see https://stackoverflow.com/questions/455434/how-should-i-use-formatmessage-properly-in-c
static
void addLastError(
   std::stringstream& s
)
{
   LPTSTR errorText = NULL;
   FormatMessage(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS | FORMAT_MESSAGE_ALLOCATE_BUFFER,
                 NULL, GetLastError(), 0, (LPTSTR)&errorText, 0, NULL);
   if( errorText != NULL )
   {
      s << errorText;
      LocalFree(errorText);
   }
   else
   {
      s << "see https://docs.microsoft.com/en-us/windows/win32/debug/system-error-codes)";
   }
}
#endif

void LibraryLoader::loadLibrary()
{
   if( libname.empty() )
   {
      throw std::runtime_error("No library name given (libname is empty)");
   }

#ifdef _WIN32
   libhandle = (void*)LoadLibraryA(libname.c_str());

   if( libhandle != NULL )
   {
      return;
   }

   std::stringstream s;
   s << "Error " << GetLastError() << " while loading DLL " << libname << " via LoadLibraryA: ";
   addLastError(s);

   /* try again with LoadLibraryExA
    * due to the use of LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, this will always fail with an invalid parameter error (87) if libname is a relative path
    */
   libhandle = (void*)LoadLibraryExA(libname.c_str(), NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);

   if( libhandle != NULL )
   {
      return;
   }

   /* skip message if LoadLibraryExA failed with invalid parameter error
    * do not confuse user just because we were too lazy to check what kind of path libname is
    */
   if( GetLastError() != 87 )
   {
      s << "Error " << GetLastError() << " while loading DLL " << libname << " via LoadLibraryExA: ";
      addLastError(s);
   }

   throw std::runtime_error(s.str());

#else
   // ToDo switch to RTLD_LAZY for performance?
   libhandle = dlopen(libname.c_str(), RTLD_NOW);
   if( libhandle == NULL )
   {
      throw std::runtime_error(dlerror());
   }

#endif
}

void LibraryLoader::unloadLibrary()
{
   if( libhandle == NULL )
   {
      return;
   }

#ifdef _WIN32
   if( FreeLibrary((HMODULE)libhandle) == 0 )
   {
      std::stringstream s;
      s << "Error " << GetLastError() << " while unloading " << libname << ": ";
      addLastError(s);
      throw std::runtime_error(s.str());
   }

#else
   if( dlclose(libhandle) != 0 )
   {
      throw std::runtime_error(dlerror());
   }
#endif
}

/** tries to load symbol from a loaded library */
void* LibraryLoader::loadSymbol(
   const std::string& symbolname  /**< base name of symbol */
)
{
   if( libhandle == NULL )
   {
      loadLibrary();
   }
   assert(libhandle != NULL);

   size_t len = symbolname.size();
   char* tripSym = new char[symbolname.size() + 2];
   void* symbol = NULL;

   for( int trip = 1; trip <= 6; trip++ )
   {
      switch( trip )
      {
         case 1: /* original */
            memcpy((void*)tripSym, (void*)symbolname.c_str(), len + 1);
            break;

         case 2: /* original_ */
            tripSym[len] = '_';
            tripSym[len + 1] = '\0';
            break;

         case 3: /* lower_ */
            for( size_t i = 0; i < len; ++i )
            {
               tripSym[i] = tolower(tripSym[i]);
            }
            break;

         case 4: /* lower */
            tripSym[len] = '\0';
            break;

         case 5: /* upper_ */
            for( size_t i = 0; i < len; ++i )
            {
               tripSym[i] = toupper(tripSym[i]);
            }
            tripSym[len] = '_';
            break;

         case 6: /* upper */
            tripSym[len] = '\0';
            break;

         default:
            ;
      }

#ifdef _WIN32
      symbol = (void*)GetProcAddress((HMODULE)libhandle, tripSym);
#else
      symbol = dlsym(libhandle, tripSym);
#endif
      if( symbol != NULL )
      {
         break;
      }
   }

   delete[] tripSym;

   if( symbol == NULL )
   {
#ifdef _WIN32
      std::stringstream s;
      s << "Error " << GetLastError() << " while loading symbol " << symbolname << " from " << libname << ": ";
      addLastError(s);
      throw std::runtime_error(s.str());
#elif defined(HAVE_DLFCN_H)
      throw std::runtime_error(dlerror());
#endif
   }

   return symbol;
}

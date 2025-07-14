// adapted from Ipopt's IpLibraryLoader

#ifndef __LIBRARYLOADER_HPP__
#define __LIBRARYLOADER_HPP__

#ifdef _WIN32
# define PIPS_SHAREDLIBPRE ""
# define PIPS_SHAREDLIBEXT ".dll"
#elif defined(__APPLE__)
# define PIPS_SHAREDLIBPRE "lib"
# define PIPS_SHAREDLIBEXT ".dylib"
#else
# define PIPS_SHAREDLIBPRE "lib"
# define PIPS_SHAREDLIBEXT ".so"
#endif

#include <string>

/** loading of a library at runtime
 *
 * wrapper around dlopen()/dlsym() and variants
 */
class LibraryLoader
{
private:
   std::string libname;
   void* libhandle;

public:
   /** unimplemented copy constructor */
   LibraryLoader(const LibraryLoader&) = delete;

   /** constructor */
   LibraryLoader(
      const std::string& libname_  /**< full name of library, can include path */
   )
      : libname(libname_),
        libhandle(NULL)
   { }

   /** destructor */
   ~LibraryLoader()
   {
      unloadLibrary();
   }

   /** unimplemented assigment operator */
   LibraryLoader& operator=(const LibraryLoader&) = delete;

   /** tries to load library */
   void loadLibrary();

   /** unload library, if loaded */
   void unloadLibrary();

   /** tries to load symbol
    *
    * calls loadLibrary() if no library loaded yet
    */
   void* loadSymbol(
      const std::string& symbolname  /**< base name of symbol */
   );
};

#endif /* __LIBRARYLOADER_HPP__ */

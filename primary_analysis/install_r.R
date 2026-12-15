# Restore the recorded dependency closure without using a private site library.
# Usage: Rscript install_r.R /absolute/new/R-library [--verify-only]
# Source installs may require a C/C++/Fortran toolchain and system libraries.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)<1) stop('Supply an explicit R library directory')
if (as.character(getRversion())!='4.5.1') stop('This reproduction requires R 4.5.1')
script <- sub('^--file=', '', commandArgs()[grepl('^--file=', commandArgs())][1])
# R's --file argument may encode spaces even when the shell correctly quotes it.
if (!file.exists(script)) script <- gsub('~+~', ' ', script, fixed=TRUE)
if (!file.exists(script)) stop('Cannot locate installer source')
lock <- read.delim(file.path(dirname(normalizePath(script)), 'requirements-r.tsv'),
                   stringsAsFactors=FALSE, check.names=FALSE, na.strings='')
lib <- normalizePath(args[1], mustWork=FALSE)
if (lib %in% c('/',path.expand('~'),normalizePath(dirname(script)))) stop('Unsafe library directory')
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .Library), include.site=FALSE)
verify <- '--verify-only' %in% args
done <- character(); pending <- lock$package
while(length(pending)) {
  advanced <- FALSE
  for (name in pending) {
    row <- lock[lock$package==name,,drop=FALSE]
    dependencies <- if(is.na(row$dependencies)) character() else strsplit(row$dependencies,',',fixed=TRUE)[[1]]
    if (!all(dependencies %in% done)) next
    installed <- installed.packages(lib.loc=.libPaths())
    matches <- name %in% rownames(installed) && installed[name,'Version']==row$version
    if (!matches) {
      if (verify) stop(paste('Missing exact version:', name, row$version))
      if (Sys.info()[['sysname']]=='Darwin' && grepl('aarch64',R.version$platform)) {
        binary <- file.path(lib,paste0(name,'_',row$version,'.tgz'))
        url <- paste0('https://cran.r-project.org/bin/macosx/big-sur-arm64/contrib/4.5/',name,'_',row$version,'.tgz')
        result <- try(download.file(url,binary,mode='wb',quiet=TRUE),silent=TRUE)
        if (!inherits(result,'try-error') && result==0) {
          install.packages(binary,repos=NULL,type='mac.binary',lib=lib)
          installed <- installed.packages(lib.loc=.libPaths())
          matches <- name %in% rownames(installed) && installed[name,'Version']==row$version
        }
      }
      if (matches) {
        done<-c(done,name);pending<-setdiff(pending,name);advanced<-TRUE
        next
      }
      archive <- file.path(lib,paste0(name,'_',row$version,'.tar.gz'))
      urls <- c(paste0('https://cran.r-project.org/src/contrib/',name,'_',row$version,'.tar.gz'),
                paste0('https://cran.r-project.org/src/contrib/Archive/',name,'/',name,'_',row$version,'.tar.gz'))
      downloaded <- FALSE
      for (url in urls) {
        result <- try(download.file(url,archive,mode='wb',quiet=TRUE),silent=TRUE)
        if (!inherits(result,'try-error') && result==0) {downloaded<-TRUE;break}
      }
      if (!downloaded) stop(paste('Exact source version unavailable:',name,row$version))
      install.packages(archive,repos=NULL,type='source',lib=lib,Ncpus=2)
      installed <- installed.packages(lib.loc=.libPaths())
      if (!(name %in% rownames(installed)) || installed[name,'Version']!=row$version) stop(paste('Installation failed:',name))
    }
    done<-c(done,name);pending<-setdiff(pending,name);advanced<-TRUE
  }
  if(!advanced) stop('Dependency cycle or incomplete lock')
}
if(!requireNamespace('logistf',quietly=TRUE)) stop('logistf failed to load')
writeLines(capture.output(sessionInfo()),file.path(lib,'verified-session.txt'))
write.table(installed.packages(lib.loc=.libPaths())[lock$package,c('Package','Version','LibPath')],
            file.path(lib,'verified-packages.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
cat('Verified',length(done),'pinned R dependencies without the site library\n')

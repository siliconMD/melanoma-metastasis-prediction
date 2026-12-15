# Association inference only. No EBM or LR prediction benchmark is fitted.
# Dependencies: logistf 1.26.1 (and its CRAN imports), R 4.5.1 used originally.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 3L)
jobdir <- args[1]; tabledir <- args[2]; datadir <- args[3]
stopifnot(requireNamespace("logistf", quietly=TRUE))
stopifnot(as.character(packageVersion("logistf")) == "1.26.1")
options(digits=17)
jobs <- read.csv(file.path(jobdir,"jobs.csv"), stringsAsFactors=FALSE)
results <- list(); diagnostics <- list()
for (k in seq_len(nrow(jobs))) {
  j <- jobs[k,]
  d <- read.csv(file.path(jobdir,paste0(j$id,".csv")),check.names=FALSE)
  terms <- setdiff(names(d),"outcome_m1")
  f <- reformulate(terms,response="outcome_m1",intercept=FALSE)
  warnings <- character()
  cat("Fitting",j$id,"n =",nrow(d),"events =",sum(d$outcome_m1),"\n")
  fit <- withCallingHandlers(logistf::logistf(f,data=d,pl=TRUE,firth=TRUE,
    flic=FALSE,na.action=na.fail,
    control=logistf::logistf.control(maxit=300,maxhs=0,maxstep=5,
      lconv=1e-8,gconv=1e-7,xconv=1e-7),
    plcontrol=logistf::logistpl.control(maxit=400,maxhs=0,maxstep=5,
      lconv=1e-8,xconv=1e-7)),
    warning=function(w) {warnings <<- c(warnings,conditionMessage(w));invokeRestart("muffleWarning")})
  stopifnot(identical(names(fit$coefficients),terms),fit$n==nrow(d),
    length(warnings)==0,max(abs(fit$conv)) < 1e-5,max(abs(fit$pl.conv)) < 1e-5,
    all(is.finite(c(fit$coefficients,fit$ci.lower,fit$ci.upper,fit$prob))),
    all(fit$ci.lower < fit$coefficients),all(fit$ci.upper > fit$coefficients))
  results[[k]] <- data.frame(population=j$population,model=j$model,term=terms,
    n=nrow(d),events=sum(d$outcome_m1),beta=unname(fit$coefficients),
    OR=exp(unname(fit$coefficients)),lower_95=exp(unname(fit$ci.lower)),
    upper_95=exp(unname(fit$ci.upper)),beta_lower_95=unname(fit$ci.lower),
    beta_upper_95=unname(fit$ci.upper),p_value=unname(fit$prob),
    method="Firth penalized maximum likelihood",ci_method="Profile penalized likelihood",
    stringsAsFactors=FALSE)
  diagnostics[[k]] <- data.frame(population=j$population,model=j$model,
    n=fit$n,parameters=length(terms),rank=qr(as.matrix(d[terms]))$rank,
    fit_change_loglik=fit$conv[1],fit_max_score=fit$conv[2],
    fit_change_beta=fit$conv[3],max_profile_convergence_error=max(abs(fit$pl.conv)),
    max_profile_iterations=max(fit$pl.iter),warnings=paste(warnings,collapse="; "),
    R_version=as.character(getRversion()),logistf_version=as.character(packageVersion("logistf")))
  # Full local-only objects retain profile histories for numerical audit.
  saveRDS(fit,file.path(datadir,paste0("V2_firth_associations_",j$id,"_LOCAL_ONLY.rds")))
  cat("Completed",j$id,"score",fit$conv[2],"profile error",max(abs(fit$pl.conv)),"\n")
  if(length(warnings)) cat(paste(warnings,collapse="\n"),"\n")
}
write.csv(do.call(rbind,results),file.path(tabledir,"V2_firth_associations_coefficients.csv"),row.names=FALSE)
write.csv(do.call(rbind,diagnostics),file.path(tabledir,"V2_firth_associations_fit_diagnostics.csv"),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(tabledir,"V2_firth_associations_R_session.txt"))
